"""
Compiled simulation engine for the supply-chain model.

The object model (``prisk.asset``, ``prisk.kernel``) is the readable reference
implementation of the model. This module runs the same daily dynamics on arrays,
compiled with numba, and is ~100x faster. It follows the reference step by step,
in the same order and with the same floating-point expressions, so that both
engines give bit-for-bit identical results in a deterministic configuration
(see ``tests/test_engine.py``). With random lead times, transport times and
demand noise both engines sample the same distributions, but from different
random-number streams.

Usage: ``Kernel.run(..., engine="compiled")`` (the default). Hazard messages are
taken from the kernel's queue: their capital damage is booked by the asset
objects (``Asset.record_damage``, including insurers), and their production
shocks are passed to the compiled day loop. Afterwards the business-disruption
paths and the production histories are written back to the asset objects, so
that valuation (``Asset.npv`` etc.) works unchanged.

The engine supports networks of ``ProducingAsset`` objects starting from their
initial state (no history, no open orders, no active shocks).
"""

from functools import lru_cache
from typing import List

import numpy as np
from numba import njit

from prisk.kernel.message import (
    EndOfDayEvent,
    FloodEvent,
    InsuranceDropoutEvent,
    StartofYearEvent,
    TropicalCycloneEvent,
)

ORDER_CAPACITY = 256  # initial number of open orders per supplier (grown when needed)
SHOCK_CAPACITY = 16  # initial number of simultaneous shocks per asset (grown when needed)

OK, ORDER_OVERFLOW, SHOCK_OVERFLOW = 0, 1, 2


# ----------------------------------------------------------------------------
# Compiled day loop
# ----------------------------------------------------------------------------
@njit(cache=True)
def _bottleneck(i, slot_start, slot_r, slot_iin):
    """ProducingAsset.bottleneck_production"""
    max_production = 1e100
    for k in range(slot_start[i], slot_start[i + 1]):
        value = slot_iin[k] / slot_r[k]
        if value < max_production:
            max_production = value
    return max_production


@njit(cache=True)
def _disrupted(i, C, CUR, slot_start, slot_r, slot_iin):
    """Asset.disrupted"""
    return C[i] < CUR[i] or _bottleneck(i, slot_start, slot_r, slot_iin) < CUR[i]


@njit(cache=True)
def _progress(elapsed, recovery_time, delay):
    """prisk.shock.shock.recovery_progress"""
    if delay <= 0.0:
        return min(max(elapsed / recovery_time, 0.0), 1.0)
    if delay >= 1.0:
        return 1.0 if elapsed >= recovery_time else 0.0
    ramp = elapsed - delay * recovery_time
    return min(max(ramp / ((1.0 - delay) * recovery_time), 0.0), 1.0)


@njit(cache=True)
def _share(j, route, C, M, CUR, slot_start, slot_r, slot_iin):
    """Weight of supplier j in the split of an order: 1 for fixed shares (route 0),
    its available capacity relative to normal output for route 2."""
    if route == 0:
        return 1.0
    available = min(C[j], M[j], _bottleneck(j, slot_start, slot_r, slot_iin))
    return max(min(available / CUR[j], 1.0), 0.0) if CUR[j] > 0 else 0.0


@njit(cache=True)
def _lead(pair, i, t, LINK_LEAD, LINK_RAIL, RAIL_LAG):
    """Transit days of an order placed on day t over link `pair` (supp CSR position): the link's base
    transit time plus, on rail links, the seasonal rail lag of the client (fractions rounded at random,
    so that the mean is right)."""
    days = LINK_LEAD[pair]
    if LINK_RAIL[pair]:
        lag = RAIL_LAG[i, t % 365]
        if lag > 0.0:
            whole = np.floor(lag)
            days += int(whole) + (1 if np.random.random() < lag - whole else 0)
    return days


@njit(cache=True)
def _place(j, i, k, quantity, t, extra_days, TRANSPORT, o_n, o_client, o_slot, o_qty, o_time, o_ttd,
           o_fulfilled, LD):
    """An order of client i (input slot k) at supplier j."""
    if o_n[j] >= o_qty.shape[1]:
        return ORDER_OVERFLOW
    o = o_n[j]
    o_client[j, o] = i
    o_slot[j, o] = k
    o_qty[j, o] = quantity
    o_time[j, o] = t
    o_ttd[j, o] = (np.random.randint(0, TRANSPORT[j]) if TRANSPORT[j] > 1 else 0) + extra_days
    o_fulfilled[j, o] = False
    o_n[j] += 1
    LD[j] += quantity
    return OK


@njit(cache=True)
def _simulate(
    T, seed,
    # assets
    M, C, CUR, I, IMAX, IDES, LO, HI, TRANSPORT, CAP_FACTOR, FD0, FD_VOL, FD, MARGIN,  # noqa: E741 (I = inventory)
    REORDER_POINT, INPUT_DESIRED, P, PLEN,
    # input slots (one per asset x input product) and their suppliers
    slot_start, slot_r0, slot_iin, slot_supp_start, slot_supp,
    # all suppliers of each asset (any product), and all clients of each asset
    supp_start, supp, client_start, client,
    # orders, stored per supplier in order of creation
    o_n, o_client, o_slot, o_qty, o_time, o_ttd, o_fulfilled,
    # production shocks, stored per asset
    sh_n, sh_start, sh_end, sh_rec, sh_size, sh_orig,
    # hazard shocks, sorted by time
    ev_time, ev_asset, ev_size, ev_rec,
    # outputs (PROD_HIST and CONS_HIST are day x asset)
    BD, UP, DOWN, DIRECT, HIST, PROD_HIST, CONS_HIST, STOCK_HIST,
    # BINOM_CDF[m, n, x] = P(Binomial(n, 1/m) <= x)
    BINOM_CDF,
    # rerouting (per asset; per input slot: backup suppliers and days of low stock)
    ROUTE, SW_DELAY, SW_THRESH, BK_TRANSPORT, OUTLET, slot_bk_start, slot_bk, SHORT,
    # share of the downtime without output before the linear recovery, per asset
    RDELAY,
    # rail closures: CLOSED[b, t] for b in the supp CSR (link client <- supplier closed on day t);
    # position in the supp CSR of every slot supplier and slot backup
    CLOSED, slot_supp_pair, slot_bk_pair,
    # seasonality (per asset and day of the year): DPROF multiplies final demand, MPROF caps
    # output (fraction of normal output; inf = no cap). Normal output on a day is
    # min(DPROF, MPROF) times the stable level; with DPROF = 1 and MPROF = inf nothing changes.
    DPROF, MPROF,
    # contracted share of every slot supplier relative to the largest in its slot (input weights)
    slot_w,
    # per asset: extra output above the stable level when a client is disrupted counts as a gain
    CREDIT,
    # per asset and day of the year: multiplier of its recipes (dynamic input recipes; 1 = constant)
    RMULT,
    # per asset and day of the year: desired output stock (pithead stock target; default the constant
    # IDES), and the cap on what it can dispatch per day, fraction of normal output (inf = none)
    IDES_T, DCAP,
    # transit: base days per link (supp CSR), whether it runs on the mainline rail network, and the
    # seasonal rail lag per client and day of the year (days; rail congestion, prisk.plant_stocks)
    LINK_LEAD, LINK_RAIL, RAIL_LAG,
    # per asset and day of the year: expected input in transit (days of input at maximum capacity);
    # the low-stock test of the backup switch compares the on-site stock with INPUT_DESIRED - TRANSIT_T
    TRANSIT_T,
):
    N = M.shape[0]
    slot_r = slot_r0.copy()  # recipes of the day (slot_r0 times RMULT)
    np.random.seed(seed)
    F = np.zeros(N)
    S = np.zeros(N)
    LD = np.zeros(N)
    SSUM = CUR.copy()  # stable_production_sum
    SCOUNT = np.ones(N)  # stable_production_count
    in_order = np.zeros(slot_r.shape[0])
    disrupted = np.zeros(N, dtype=np.bool_)
    n_ev = ev_time.shape[0]
    e = 0
    for i in range(N):
        FD[i] = FD[i] * DPROF[i, 0]

    for t in range(T):
        # --- recipes of the day ---------------------------------------------------
        for i in range(N):
            for k in range(slot_start[i], slot_start[i + 1]):
                slot_r[k] = slot_r0[k] * RMULT[i, t % 365]
        # --- hazard shocks that occur before the end of day t -------------------
        while e < n_ev and ev_time[e] <= t:
            i = ev_asset[e]
            size = ev_size[e]
            if sh_n[i] >= sh_start.shape[1]:
                return SHOCK_OVERFLOW
            s = sh_n[i]
            sh_start[i, s] = ev_time[e]
            sh_end[i, s] = int(ev_time[e] + ev_rec[e])
            sh_rec[i, s] = ev_rec[e]
            sh_size[i, s] = size
            sh_orig[i, s] = M[i]
            sh_n[i] += 1
            # ProductionShock.apply
            C[i] *= 1 - size
            for q in range(PLEN[i]):
                P[i, q] *= 1 - size
            I[i] *= 1 - size
            for k in range(slot_start[i], slot_start[i + 1]):
                if slot_iin[k] > 0:
                    slot_iin[k] = slot_iin[k] * (1 - size)
            e += 1

        # --- 1. demand forecast (exponential smoothing of the last 10 days) -----
        for i in range(N):
            if t > 5:
                first = t - 10 if t > 10 else 0
                smoothed = HIST[i, first]
                for q in range(first + 1, t):
                    smoothed = 0.05 * HIST[i, q] + (1 - 0.05) * smoothed
                F[i] = np.floor(smoothed)
            else:
                F[i] = M[i] * 0.8

        # --- 2. receive shipments whose transport time has elapsed --------------
        for i in range(N):
            for b in range(supp_start[i], supp_start[i + 1]):
                j = supp[b]
                w = 0
                for o in range(o_n[j]):
                    if o_client[j, o] == i and o_fulfilled[j, o] and o_ttd[j, o] <= 0 and not CLOSED[b, t]:
                        slot_iin[o_slot[j, o]] += o_qty[j, o]
                        continue  # received: removed from the supplier's orders
                    if w != o:
                        o_client[j, w] = o_client[j, o]
                        o_slot[j, w] = o_slot[j, o]
                        o_qty[j, w] = o_qty[j, o]
                        o_time[j, w] = o_time[j, o]
                        o_ttd[j, w] = o_ttd[j, o]
                        o_fulfilled[j, w] = o_fulfilled[j, o]
                    w += 1
                o_n[j] = w

        # --- 3. production schedule ----------------------------------------------
        for i in range(N):
            desired_inventory_change = IDES_T[i, t % 365] - I[i]
            in_production = 0.0
            for q in range(PLEN[i]):
                in_production += P[i, q]
            expected_lead_time = (LO[i] + HI[i]) / 2
            pipeline_gap = expected_lead_time * F[i] - in_production
            order_backlog = 0.0
            for o in range(o_n[i]):
                if not o_fulfilled[i, o]:
                    order_backlog += o_qty[i, o]
            desired = F[i] + desired_inventory_change + pipeline_gap + 0.0 + order_backlog
            capacity = np.ceil(min(C[i], M[i], CUR[i] * MPROF[i, t % 365]))
            bottleneck = _bottleneck(i, slot_start, slot_r, slot_iin)
            S[i] = max(0.0, min(capacity, desired, bottleneck))

        # --- 4. use inputs and order new inputs (per asset, in order) ------------
        for i in range(N):
            for k in range(slot_start[i], slot_start[i + 1]):
                used = np.ceil(S[i] * slot_r[k])
                slot_iin[k] = np.ceil(slot_iin[k] - used)
                # consecutive days of low input stock (triggers the use of backup suppliers)
                if slot_iin[k] < SW_THRESH[i] * slot_r[k] * M[i] * (INPUT_DESIRED[i, t % 365] - TRANSIT_T[i, t % 365]):
                    SHORT[k] += 1
                else:
                    SHORT[k] = 0
            # quantity already on order, per input product (in order of the orders)
            for k in range(slot_start[i], slot_start[i + 1]):
                in_order[k] = 0.0
            for b in range(supp_start[i], supp_start[i + 1]):
                j = supp[b]
                for o in range(o_n[j]):
                    if o_client[j, o] == i:
                        in_order[o_slot[j, o]] += o_qty[j, o]
            for k in range(slot_start[i], slot_start[i + 1]):
                recipe_quantity = slot_r[k] * M[i]
                reorder_point = np.floor(recipe_quantity * REORDER_POINT[i, t % 365])
                if slot_iin[k] + in_order[k] < reorder_point:
                    desired_inventory = recipe_quantity * INPUT_DESIRED[i, t % 365]
                    order_quantity = np.ceil(desired_inventory - slot_iin[k] - in_order[k])
                    if order_quantity > 0.01:
                        if ROUTE[i] == 1:
                            # reference model: equal split over the suppliers that are not
                            # disrupted (over all of them if every supplier is disrupted)
                            # (weighted by the contracted shares: equal shares give the equal split)
                            n_available = 0
                            w_available = 0.0
                            w_all = 0.0
                            for b in range(slot_supp_start[k], slot_supp_start[k + 1]):
                                w_all += slot_w[b]
                                if not _disrupted(slot_supp[b], C, CUR, slot_start, slot_r, slot_iin) \
                                        and not CLOSED[slot_supp_pair[b], t]:
                                    n_available += 1
                                    w_available += slot_w[b]
                            use_all = n_available == 0
                            total = w_available if not use_all else w_all
                            # a backup counts as much as an average own supplier
                            w_backup = w_all / (slot_supp_start[k + 1] - slot_supp_start[k])
                            # backups (after SW_DELAY days of low stock) come on top of the own
                            # suppliers, weighted by their available capacity
                            use_backups = SW_DELAY[i] >= 0 and SHORT[k] >= SW_DELAY[i]
                            if use_backups:
                                for b in range(slot_bk_start[k], slot_bk_start[k + 1]):
                                    if not CLOSED[slot_bk_pair[b], t]:
                                        total += w_backup * _share(slot_bk[b], 2, C, M, CUR, slot_start, slot_r,
                                                                   slot_iin)
                            for b in range(slot_supp_start[k], slot_supp_start[k + 1]):
                                j = slot_supp[b]
                                if not use_all and (_disrupted(j, C, CUR, slot_start, slot_r, slot_iin)
                                                    or CLOSED[slot_supp_pair[b], t]):
                                    continue
                                quantity = min(np.ceil(order_quantity * (slot_w[b] / total)), M[j])
                                if o_n[j] >= o_qty.shape[1]:
                                    return ORDER_OVERFLOW
                                o = o_n[j]
                                o_client[j, o] = i
                                o_slot[j, o] = k
                                o_qty[j, o] = quantity
                                o_time[j, o] = t
                                o_ttd[j, o] = (np.random.randint(0, TRANSPORT[j]) if TRANSPORT[j] > 1 else 0) \
                                    + _lead(slot_supp_pair[b], i, t, LINK_LEAD, LINK_RAIL, RAIL_LAG)
                                o_fulfilled[j, o] = False
                                o_n[j] += 1
                                LD[j] += quantity
                            if use_backups:
                                for b in range(slot_bk_start[k], slot_bk_start[k + 1]):
                                    j = slot_bk[b]
                                    w = w_backup * _share(j, 2, C, M, CUR, slot_start, slot_r, slot_iin)
                                    if w <= 0.0 or CLOSED[slot_bk_pair[b], t]:
                                        continue
                                    status = _place(j, i, k, min(np.ceil(order_quantity * (w / total)), M[j]), t,
                                                    BK_TRANSPORT[i] + _lead(slot_bk_pair[b], i, t, LINK_LEAD,
                                                                            LINK_RAIL, RAIL_LAG),
                                                    TRANSPORT, o_n, o_client, o_slot, o_qty,
                                                    o_time, o_ttd, o_fulfilled, LD)
                                    if status != OK:
                                        return status
                        else:
                            # ROUTE 0: supply contracts, no rerouting: every own supplier gets its
                            # equal share of the order, also when it is disrupted, and at most its
                            # contracted share of the plant's input at maximum output per day;
                            # ROUTE 2: shares proportional to each supplier's available capacity
                            # (partly disrupted suppliers keep part of their orders)
                            use_backups = SW_DELAY[i] >= 0 and SHORT[k] >= SW_DELAY[i]
                            # weights: contracted share x availability; a backup counts as much as an
                            # average own supplier
                            total = 0.0
                            w_all = 0.0
                            for b in range(slot_supp_start[k], slot_supp_start[k + 1]):
                                w_all += slot_w[b]
                                if ROUTE[i] == 0 or not CLOSED[slot_supp_pair[b], t]:
                                    total += slot_w[b] * _share(slot_supp[b], ROUTE[i], C, M, CUR, slot_start, slot_r,
                                                                slot_iin)
                            w_backup = w_all / (slot_supp_start[k + 1] - slot_supp_start[k])
                            if use_backups:
                                for b in range(slot_bk_start[k], slot_bk_start[k + 1]):
                                    if not CLOSED[slot_bk_pair[b], t]:
                                        total += w_backup * _share(slot_bk[b], ROUTE[i], C, M, CUR, slot_start, slot_r,
                                                                   slot_iin)
                            if total <= 0.0:
                                continue
                            for b in range(slot_supp_start[k], slot_supp_start[k + 1]):
                                j = slot_supp[b]
                                w = slot_w[b] * _share(j, ROUTE[i], C, M, CUR, slot_start, slot_r, slot_iin)
                                if w <= 0.0 or (ROUTE[i] != 0 and CLOSED[slot_supp_pair[b], t]):
                                    continue
                                quantity = min(np.ceil(order_quantity * (w / total)), M[j])
                                if ROUTE[i] == 0:
                                    # at most its contracted share of the input at maximum output
                                    quantity = min(quantity, np.ceil(recipe_quantity * slot_w[b] / w_all))
                                status = _place(j, i, k, quantity, t,
                                                _lead(slot_supp_pair[b], i, t, LINK_LEAD, LINK_RAIL, RAIL_LAG),
                                                TRANSPORT, o_n, o_client, o_slot, o_qty, o_time, o_ttd,
                                                o_fulfilled, LD)
                                if status != OK:
                                    return status
                            if use_backups:
                                for b in range(slot_bk_start[k], slot_bk_start[k + 1]):
                                    j = slot_bk[b]
                                    w = w_backup * _share(j, ROUTE[i], C, M, CUR, slot_start, slot_r, slot_iin)
                                    if w <= 0.0 or CLOSED[slot_bk_pair[b], t]:
                                        continue
                                    status = _place(j, i, k, min(np.ceil(order_quantity * (w / total)), M[j]), t,
                                                    BK_TRANSPORT[i] + _lead(slot_bk_pair[b], i, t, LINK_LEAD,
                                                                            LINK_RAIL, RAIL_LAG),
                                                    TRANSPORT, o_n, o_client, o_slot, o_qty,
                                                    o_time, o_ttd, o_fulfilled, LD)
                                    if status != OK:
                                        return status

        # --- 5. produce: output enters the pipeline after its lead time ----------
        for i in range(N):
            factor = S[i] / 100
            if LO[i] == HI[i]:
                P[i, LO[i]] += 100 * factor
            else:
                # ProducingAsset.produce draws 100 uniform lead times and counts them per
                # slot; the counts are multinomial(100, uniform), drawn here directly
                # as a sequence of binomials (same distribution, far fewer draws).
                remaining = 100
                n_slots = HI[i] - LO[i] + 1
                for q in range(n_slots):
                    m = n_slots - q
                    if q == n_slots - 1:
                        count = remaining
                    elif m < BINOM_CDF.shape[0]:
                        # inverse-CDF draw from Binomial(remaining, 1/m) (lookup table)
                        u = np.random.random()
                        count = 0
                        while BINOM_CDF[m, remaining, count] < u and count < remaining:
                            count += 1
                    else:
                        count = np.random.binomial(remaining, 1.0 / m)
                    remaining -= count
                    if count > 0:
                        P[i, LO[i] + q] += count * factor

        # --- 6. output that leaves the pipeline is put to stock ------------------
        for i in range(N):
            I[i] = min(np.ceil(I[i] + P[i, 0]), IMAX[i])
            PROD_HIST[t, i] = P[i, 0]
            CONS_HIST[t, i] = C[i]
            for k in range(slot_start[i], slot_start[i + 1]):
                STOCK_HIST[t, i] += slot_iin[k]

        # --- 7. fulfil orders and final demand (first come, first served) --------
        for i in range(N):
            # dispatch cap (monsoon loading and rail): stock above the cap waits at the pithead
            held = 0.0
            if DCAP[i, t % 365] < 1e300:
                cap = DCAP[i, t % 365] * CUR[i]
                if I[i] > cap:
                    held = I[i] - cap
                    I[i] = cap
            total_value = 0.0
            for o in range(o_n[i]):
                if not o_fulfilled[i, o]:
                    total_value += o_qty[i, o]
            if I[i] >= total_value + FD[i] + 0.0:
                for o in range(o_n[i]):
                    if not o_fulfilled[i, o]:
                        o_fulfilled[i, o] = True
                        I[i] -= o_qty[i, o]
                I[i] -= FD[i]
                if I[i] < 0:
                    I[i] -= I[i]
            else:
                ratio = I[i] / (FD[i] + total_value + 0.0)
                I[i] -= ratio * FD[i]
                for o in range(o_n[i]):
                    if o_fulfilled[i, o]:
                        continue
                    if o_qty[i, o] <= I[i]:
                        o_fulfilled[i, o] = True
                        I[i] -= o_qty[i, o]
                    else:
                        # partial delivery of the first order that cannot be met: what is in
                        # stock ships now, the rest stays on order (backorder) until it can be
                        # shipped or is cancelled (step 9)
                        shipped = I[i]
                        if shipped > 0:
                            if o_n[i] >= o_qty.shape[1]:
                                return ORDER_OVERFLOW
                            n = o_n[i]
                            o_client[i, n] = o_client[i, o]
                            o_slot[i, n] = o_slot[i, o]
                            o_qty[i, n] = shipped
                            o_time[i, n] = o_time[i, o]
                            o_ttd[i, n] = o_ttd[i, o]
                            o_fulfilled[i, n] = True
                            o_n[i] += 1
                            o_qty[i, o] -= shipped
                            I[i] -= shipped
                        break
            I[i] += held

        # --- 8. shocks recover --------------------------------------------------
        for i in range(N):
            if sh_n[i] == 0:
                continue
            w = 0
            for s in range(sh_n[i]):
                if t < sh_end[i, s]:
                    sh_start[i, w] = sh_start[i, s]
                    sh_end[i, w] = sh_end[i, s]
                    sh_rec[i, w] = sh_rec[i, s]
                    sh_size[i, w] = sh_size[i, s]
                    sh_orig[i, w] = sh_orig[i, s]
                    w += 1
            sh_n[i] = w
            if w == 0:
                C[i] = M[i]
            else:
                tightest = 1e300
                for s in range(w):
                    progress = _progress(t - sh_start[i, s], sh_rec[i, s], RDELAY[i])
                    constrained = sh_orig[i, s] * (1 - sh_size[i, s] * (1 - progress))
                    if constrained <= CAP_FACTOR[i] * sh_orig[i, s]:
                        constrained = 0.0
                    if constrained < tightest:
                        tightest = constrained
                C[i] = tightest

        # --- 9. cancel orders that are not fulfilled within 5 days ---------------
        for i in range(N):
            w = 0
            for o in range(o_n[i]):
                if not o_fulfilled[i, o] and t - o_time[i, o] > 5:
                    continue
                if w != o:
                    o_client[i, w] = o_client[i, o]
                    o_slot[i, w] = o_slot[i, o]
                    o_qty[i, w] = o_qty[i, o]
                    o_time[i, w] = o_time[i, o]
                    o_ttd[i, w] = o_ttd[i, o]
                    o_fulfilled[i, w] = o_fulfilled[i, o]
                w += 1
            o_n[i] = w

        # --- 10. book disruptions and move to the next day -----------------------
        for i in range(N):
            disrupted[i] = _disrupted(i, C, CUR, slot_start, slot_r, slot_iin)
        year = t // 365
        for i in range(N):
            for o in range(o_n[i]):
                if o_fulfilled[i, o]:
                    o_ttd[i, o] -= 1
            HIST[i, t] = max(LD[i] + FD[i], 0.5 * CUR[i])
            if OUTLET[i] > 0.0:
                # a supplier whose client is disrupted sells the share OUTLET of the offtake it
                # loses (normal output minus today's demand) elsewhere (e-auction, other
                # buyers): the coal leaves its output store and it plans for that demand
                for c in range(client_start[i], client_start[i + 1]):
                    if disrupted[client[c]]:
                        extra = OUTLET[i] * max(CUR[i] * min(DPROF[i, t % 365], MPROF[i, t % 365])
                                                - (LD[i] + FD[i]), 0.0)
                        I[i] = max(I[i] - extra, 0.0)
                        HIST[i, t] = max(HIST[i, t], LD[i] + FD[i] + extra)
                        break

            latest = S[i]
            season = min(DPROF[i, t % 365], MPROF[i, t % 365])
            stable = SSUM[i] / SCOUNT[i] * season  # normal output today
            if disrupted[i]:
                over_under = latest - stable
                disruption = min(over_under * MARGIN[i], 0)
                BD[i, year] -= disruption
                if _bottleneck(i, slot_start, slot_r, slot_iin) < stable:
                    UP[i, year] -= disruption
                else:
                    DIRECT[i, year] -= min(over_under * MARGIN[i], 0)
            else:
                client_disrupted = False
                for c in range(client_start[i], client_start[i + 1]):
                    if disrupted[client[c]]:
                        client_disrupted = True
                        break
                if (latest < (1 / 1.05) * stable or latest > 1.05 * stable) and client_disrupted:
                    over_under = latest - stable
                    if not CREDIT[i]:
                        # extra output when a client restocks is not a gain (its coal has been
                        # replaced by other supply in the meantime)
                        over_under = min(over_under, 0.0)
                    BD[i, year] -= over_under * MARGIN[i]
                    DOWN[i, year] -= over_under * MARGIN[i]
                elif latest > (1 / 1.05) * stable and latest < 1.05 * stable:
                    SSUM[i] += latest / season
                    SCOUNT[i] += 1

            for q in range(PLEN[i] - 1):
                P[i, q] = P[i, q + 1]
            P[i, PLEN[i] - 1] = 0.0
            FD[i] = np.floor(np.random.normal(FD0[i] * DPROF[i, (t + 1) % 365], FD_VOL[i]))
            LD[i] = 0.0
    return OK


# ----------------------------------------------------------------------------
# Compilation of the object network into arrays, and the run
# ----------------------------------------------------------------------------
class CompiledNetwork:
    """Arrays describing a network of producing assets, in kernel order."""

    def __init__(self, assets: List, time_horizon_days: int):
        self.assets = list(assets)
        self.index = {id(a): n for n, a in enumerate(self.assets)}
        N = len(self.assets)
        self.T = int(time_horizon_days)
        years = {len(a.business_disruption_path) for a in self.assets}
        assert len(years) == 1, "all assets must have the same valuation horizon"
        self.Y = years.pop()
        for a in self.assets:
            assert len(a.total_demand_history) == 0 and not a.orders and not a.shocks, (
                f"{a}: the compiled engine starts from the initial state of the network")

        f = lambda attr: np.array([attr(a) for a in self.assets], dtype=np.float64)  # noqa: E731
        g = lambda attr: np.array([attr(a) for a in self.assets], dtype=np.int64)  # noqa: E731
        self.M = f(lambda a: a.capacity.maximum)
        self.C = f(lambda a: a.capacity.constrained)
        self.CUR = f(lambda a: a.capacity.current)
        self.I = f(lambda a: a.inventory.current)
        self.IMAX = f(lambda a: a.inventory.maximum)
        self.IDES = f(lambda a: a.inventory.desired)
        self.LO = g(lambda a: a._lower_bound_lead_time)
        self.HI = g(lambda a: a._upper_bound_lead_time)
        self.TRANSPORT = g(lambda a: a._transportation_lead_time)
        self.CAP_FACTOR = f(lambda a: a.capacity_factor)
        self.FD0 = f(lambda a: a.final_demand.initial)
        self.FD_VOL = f(lambda a: a.final_demand.volatility())
        self.FD = f(lambda a: a.final_demand.current)
        self.MARGIN = f(lambda a: a.daily_margin_per_unit)
        # input stock target and reorder point per asset and day of the year (days of input at maximum
        # capacity): a plant's `input_stock_profile` (observed seasonal stocks), else its constant values
        self.REORDER_POINT = np.array([a.input_stock_profile if a.input_stock_profile is not None
                                       else np.full(365, float(a.reorder_point)) for a in self.assets])
        self.INPUT_DESIRED = np.array([a.input_stock_profile if a.input_stock_profile is not None
                                       else np.full(365, float(a.input_inventory_desired)) for a in self.assets])
        # expected input in transit per asset and day (prisk.experiment.coal_in_transit; zero = the low-stock
        # test of the backup switch uses the whole target)
        self.TRANSIT_T = np.array([np.asarray(a.transit_profile, dtype=float) if getattr(a, "transit_profile", None)
                                   is not None else np.zeros(365) for a in self.assets])
        self.PLEN = g(lambda a: len(a.production_pipeline))
        self.CREDIT = np.array([a.credit_catch_up for a in self.assets], dtype=np.bool_)
        self.IDES_T = np.repeat(self.IDES[:, None], 365, axis=1)
        self.DCAP = np.full((N, 365), np.inf)
        for n, a in enumerate(self.assets):
            if a.stock_target_profile is not None:  # days of normal output
                self.IDES_T[n] = a.stock_target_profile * a.capacity.current
            if a.dispatch_cap_profile is not None:
                self.DCAP[n] = a.dispatch_cap_profile
        self.RMULT = np.ones((N, 365))
        for n, a in enumerate(self.assets):
            if a.recipe_profile is not None:
                self.RMULT[n] = a.recipe_profile
        # seasonality: 365 daily factors per asset (prisk.seasonality)
        self.DPROF = np.ones((N, 365))
        self.MPROF = np.full((N, 365), np.inf)
        for n, a in enumerate(self.assets):
            if a.demand_profile is not None:
                self.DPROF[n] = a.demand_profile
            if a.output_cap_profile is not None:
                self.MPROF[n] = a.output_cap_profile
        self.P = np.zeros((N, max(self.PLEN.max(), 1)))
        for n, a in enumerate(self.assets):
            self.P[n, : self.PLEN[n]] = a.production_pipeline

        # input slots: one per asset and input product, in recipe order
        slot_start, slot_r, slot_iin, slot_supp_start, slot_supp, slot_w = [0], [], [], [0], [], []
        self.slot_of = {}
        for n, a in enumerate(self.assets):
            for product, recipe in a.recipe.items():
                self.slot_of[(n, product)] = len(slot_r)
                slot_r.append(recipe)
                slot_iin.append(a.input_inventory[product])
                own = [s for s in a.suppliers if s.product == product]
                slot_supp.extend(self._idx(s) for s in own)
                # contracted share of each supplier in the slot, relative to the largest (1.0 for
                # all if the recipes are equal, so that the order split is unchanged)
                largest = max(a._supplier_recipes[s] for s in own) if own else 1.0
                slot_w.extend(a._supplier_recipes[s] / largest for s in own)
                slot_supp_start.append(len(slot_supp))
            slot_start.append(len(slot_r))
        self.slot_start = np.array(slot_start, dtype=np.int64)
        self.slot_r = np.array(slot_r, dtype=np.float64)
        self.slot_iin = np.array(slot_iin, dtype=np.float64)
        self.slot_supp_start = np.array(slot_supp_start, dtype=np.int64)
        self.slot_supp = np.array(slot_supp, dtype=np.int64)
        self.slot_w = np.array(slot_w, dtype=np.float64)

        # backup suppliers per input slot (used after `switch_delay` days of low stock)
        slot_bk_start, slot_bk = [0], []
        for a in self.assets:
            for product in a.recipe:
                slot_bk.extend(self._idx(s) for s in a.backup_suppliers.get(product, []))
                slot_bk_start.append(len(slot_bk))
        self.slot_bk_start = np.array(slot_bk_start, dtype=np.int64)
        self.slot_bk = np.array(slot_bk, dtype=np.int64)
        self.ROUTE = g(lambda a: {"none": 0, "equal": 1, "capacity": 2}[a.rerouting])
        self.SW_DELAY = g(lambda a: a.switch_delay)
        self.SW_THRESH = f(lambda a: a.switch_threshold)
        self.BK_TRANSPORT = g(lambda a: a.backup_transport_days)
        self.OUTLET = f(lambda a: a.surplus_outlet)
        self.RDELAY = f(lambda a: a.recovery_delay)

        # every asset an asset can receive goods from: its suppliers, then its backups
        def sources(a):
            out = list(a.suppliers)
            for backups in a.backup_suppliers.values():
                out.extend(s for s in backups if s not in out)
            return [self._idx(s) for s in out]

        self.supp_start, self.supp = self._csr([sources(a) for a in self.assets])

        # rail closures per (client, source) position in the supp CSR, and the position of
        # every slot supplier and slot backup in it
        self.CLOSED = np.zeros((max(len(self.supp), 1), self.T), dtype=np.bool_)
        position = {}
        for n, a in enumerate(self.assets):
            for b in range(self.supp_start[n], self.supp_start[n + 1]):
                position[(n, int(self.supp[b]))] = b
            for supplier, intervals in a.rail_closures.items():
                b = position.get((n, self._idx(supplier)))
                if b is None:
                    continue
                for start, end in intervals:
                    self.CLOSED[b, max(int(start), 0):min(int(np.ceil(end)), self.T)] = True
        slot_supp_pair, slot_bk_pair = [], []
        for n, a in enumerate(self.assets):
            for product in a.recipe:
                slot_supp_pair.extend(position[(n, self._idx(s))] for s in a.suppliers if s.product == product)
                slot_bk_pair.extend(position[(n, self._idx(s))] for s in a.backup_suppliers.get(product, []))
        self.slot_supp_pair = np.array(slot_supp_pair, dtype=np.int64)
        self.slot_bk_pair = np.array(slot_bk_pair, dtype=np.int64)
        # transit per (client, source) link: base days and rail flag (asset.link_lead / link_rail), and the
        # seasonal rail lag of every client (asset.rail_lag_profile)
        self.LINK_LEAD = np.zeros(max(len(self.supp), 1), dtype=np.int64)
        self.LINK_RAIL = np.zeros(max(len(self.supp), 1), dtype=np.bool_)
        self.RAIL_LAG = np.zeros((N, 365))
        for n, a in enumerate(self.assets):
            for supplier, days in a.link_lead.items():
                b = position.get((n, self._idx(supplier)))
                if b is not None:
                    self.LINK_LEAD[b] = int(days)
                    self.LINK_RAIL[b] = bool(a.link_rail.get(supplier, False))
            if a.rail_lag_profile is not None:
                self.RAIL_LAG[n] = a.rail_lag_profile
        self.client_start, self.client = self._csr([[self._idx(c) for c in a.clients] for a in self.assets])

    def _idx(self, asset) -> int:
        if id(asset) not in self.index:
            raise ValueError(f"{asset} is linked in the supply chain but does not belong to a firm")
        return self.index[id(asset)]

    @staticmethod
    def _csr(lists):
        start = np.zeros(len(lists) + 1, dtype=np.int64)
        start[1:] = np.cumsum([len(x) for x in lists])
        flat = np.array([v for x in lists for v in x], dtype=np.int64)
        return start, flat


@lru_cache(maxsize=None)
def _binomial_cdf_table(max_slots: int = 8, n_max: int = 100) -> np.ndarray:
    """P(Binomial(n, 1/m) <= x) for m < max_slots, n <= n_max, x <= n."""
    from scipy.stats import binom

    table = np.ones((max_slots, n_max + 1, n_max + 1))
    x = np.arange(n_max + 1)
    for m in range(2, max_slots):
        for n in range(n_max + 1):
            table[m, n] = binom.cdf(x, n, 1.0 / m)
    return table


def run_compiled(kernel, time_horizon: int, seed: int) -> None:
    """Run ``kernel`` with the compiled engine (see the module docstring)."""
    net = CompiledNetwork(kernel.producing_assets, time_horizon)

    # Process the message queue in order: book capital damages, insurance
    # premiums and dropouts on the objects, collect the production shocks.
    shocks = []
    while not kernel.messages.empty():
        message = kernel.messages.get()
        if message.time >= time_horizon:
            break
        if isinstance(message, StartofYearEvent):
            for insurer in kernel.insurers:
                insurer.collect_premiums(message.time)
        elif isinstance(message, (FloodEvent, TropicalCycloneEvent)):
            asset = message.asset
            if isinstance(message, FloodEvent):
                damage, downtime = asset.flood_impact(message.depth)
            else:
                damage, downtime = asset.tc_impact_parameters(message.wind_speed)
            asset.record_damage(message.time, asset.repair_adjusted(message.time, damage, downtime))
            if downtime > 0 and id(asset) in net.index:
                shocks.append((float(message.time), net.index[id(asset)], 1.0, float(downtime)))
        elif isinstance(message, InsuranceDropoutEvent):
            message.asset.remove_insurer()
        elif isinstance(message, EndOfDayEvent):
            continue
    ev = np.array(shocks, dtype=np.float64).reshape(-1, 4)

    N, T, Y = len(net.assets), net.T, net.Y
    order_capacity, shock_capacity = ORDER_CAPACITY, SHOCK_CAPACITY
    while True:
        state = {name: getattr(net, name).copy() for name in ("C", "I", "FD", "P", "slot_iin")}
        orders = dict(
            o_n=np.zeros(N, dtype=np.int64),
            o_client=np.zeros((N, order_capacity), dtype=np.int64),
            o_slot=np.zeros((N, order_capacity), dtype=np.int64),
            o_qty=np.zeros((N, order_capacity)),
            o_time=np.zeros((N, order_capacity), dtype=np.int64),
            o_ttd=np.zeros((N, order_capacity), dtype=np.int64),
            o_fulfilled=np.zeros((N, order_capacity), dtype=np.bool_),
        )
        shock_state = dict(
            sh_n=np.zeros(N, dtype=np.int64),
            sh_start=np.zeros((N, shock_capacity)),
            sh_end=np.zeros((N, shock_capacity), dtype=np.int64),
            sh_rec=np.zeros((N, shock_capacity)),
            sh_size=np.zeros((N, shock_capacity)),
            sh_orig=np.zeros((N, shock_capacity)),
        )
        out = dict(BD=np.zeros((N, Y)), UP=np.zeros((N, Y)), DOWN=np.zeros((N, Y)),
                   DIRECT=np.zeros((N, Y)), HIST=np.zeros((N, T)),
                   PROD_HIST=np.zeros((T, N)), CONS_HIST=np.zeros((T, N)), STOCK_HIST=np.zeros((T, N)))
        status = _simulate(
            T, seed,
            net.M, state["C"], net.CUR, state["I"], net.IMAX, net.IDES, net.LO, net.HI,
            net.TRANSPORT, net.CAP_FACTOR, net.FD0, net.FD_VOL, state["FD"], net.MARGIN,
            net.REORDER_POINT, net.INPUT_DESIRED, state["P"], net.PLEN,
            net.slot_start, net.slot_r, state["slot_iin"], net.slot_supp_start, net.slot_supp,
            net.supp_start, net.supp, net.client_start, net.client,
            *orders.values(), *shock_state.values(),
            ev[:, 0].copy(), ev[:, 1].astype(np.int64), ev[:, 2].copy(), ev[:, 3].copy(),
            *out.values(),
            _binomial_cdf_table(),
            net.ROUTE, net.SW_DELAY, net.SW_THRESH, net.BK_TRANSPORT, net.OUTLET,
            net.slot_bk_start, net.slot_bk, np.zeros(net.slot_r.shape[0], dtype=np.int64),
            net.RDELAY,
            net.CLOSED, net.slot_supp_pair, net.slot_bk_pair,
            net.DPROF, net.MPROF, net.slot_w, net.CREDIT, net.RMULT, net.IDES_T, net.DCAP,
            net.LINK_LEAD, net.LINK_RAIL, net.RAIL_LAG, net.TRANSIT_T,
        )
        if status == ORDER_OVERFLOW:
            order_capacity *= 4
        elif status == SHOCK_OVERFLOW:
            shock_capacity *= 4
        else:
            break

    # Write the results back to the asset objects. The daily histories are views
    # into the three day x asset arrays (no per-asset copies: thousands of small
    # arrays fragment the allocator, and memory then grows with every run).
    for n, a in enumerate(net.assets):
        a.business_disruption_path = a.business_disruption_path + out["BD"][n]
        a.upstream_shocks = a.upstream_shocks + out["UP"][n]
        a.downstream_shocks = a.downstream_shocks + out["DOWN"][n]
        a.direct_disruptions = a.direct_disruptions + out["DIRECT"][n]
        a._ProducingAsset__production_history = out["PROD_HIST"][:, n]
        a._ProducingAsset__constrained_history = out["CONS_HIST"][:, n]
        a.input_stock_history = out["STOCK_HIST"][:, n]  # all inputs, end of production (step 6)
        a._ProducingAsset__total_demand_history = out["HIST"][n]
        a.capacity.constrained = state["C"][n]
        a.inventory.current = state["I"][n]
    kernel.internal_time = time_horizon
