"""Tables of the paper, from the simulation results.

Writes results/tables/<table>.csv (full precision, with n_seeds and bootstrap
intervals) and results/tables/<table>.tex (booktabs rows to \\input in the
manuscript or the slides). Experiments without results yet are left out and
listed; the tables carry the number of seeds they are based on.

Usage::

    python -m analysis.tables
"""

import re
import sys

import numpy as np
import pandas as pd

from analysis import data
from analysis.style import PROTECTION_LABEL, SCENARIO_LABEL, STRATEGY_LABEL
from prisk import paths

SCENARIOS = ["present", "ssp126", "ssp585"]
PROTECTIONS = {5: "low", 25: "medium", 100: "high"}
STRATEGIES = ["random", "highest_exposure", "highest_degree", "own_loss", "systemic_loss"]
PAPER_STRATEGIES = ["random", "highest_exposure", "highest_degree"]  # the paper and SI report these three (authors)
N_ADAPTED = [0, 50, 100, 150, 200, 250]
INVENTORY = [5, 25, 50]  # inventory_days: 0.2x, 1x and 2x the observed plant stocks (prisk.plant_stocks)
STOCK_LABEL = {5: "0.2x observed", 25: "observed", 50: "2x observed"}


def main_name(scenario: str, protection: int, inventory: int = 25) -> str:
    return f"{scenario}_{inventory}_inventory_{PROTECTIONS[protection]}_protection"


def adaptation_name(strategy: str, n: int) -> str:
    base = main_name("ssp585", 5)
    return base if n == 0 else f"{base}_{strategy}_{n}"


SENSITIVITY = [  # (group, label, experiment, baseline experiment)
    ("Flood downtime curve", "capped at 180 days", "present_low_protection_downtime_cap_180", main_name("present", 5)),
    ("Flood downtime curve", "capped at 90 days", "present_low_protection_downtime_cap_90", main_name("present", 5)),
    ("Flood downtime curve", "capped at 180 days", "ssp585_low_protection_downtime_cap_180", main_name("ssp585", 5)),
    ("Flood downtime curve", "capped at 90 days", "ssp585_low_protection_downtime_cap_90", main_name("ssp585", 5)),
    ("Flood downtime curve", "capped at 180 days", "ssp585_high_protection_downtime_cap_180", main_name("ssp585", 100)),
    ("Flood downtime curve", "capped at 90 days", "ssp585_high_protection_downtime_cap_90", main_name("ssp585", 100)),
    ("Cyclone-flood coupling", "prior k = 0.5", "present_low_protection_coupling_prior_05", main_name("present", 5)),
    ("Cyclone-flood coupling", "prior k = 10", "present_low_protection_coupling_prior_10", main_name("present", 5)),
    ("Cyclone-flood coupling", "prior k = 0.5", "ssp585_low_protection_coupling_prior_05", main_name("ssp585", 5)),
    ("Cyclone-flood coupling", "prior k = 10", "ssp585_low_protection_coupling_prior_10", main_name("ssp585", 5)),
    ("Cyclone projections", "Knutson 5th/10th pct.", "ssp585_low_protection_tc_percentile_low", main_name("ssp585", 5)),
    ("Cyclone projections", "Knutson 90th/95th pct.", "ssp585_low_protection_tc_percentile_high", main_name("ssp585", 5)),
]


# Supply-chain behaviour (REVISION_NOTES.md section 12): (group, label, experiment, counterfactual
# without links, macro name). SSP5-8.5, low protection unless stated; each variant changes one
# rule of the base case (capacity split, domestic grades substitutable, new suppliers within
# 1,000 km after 14 days, half of lost offtake sold elsewhere, mines dewatered first).
ISO = "ssp585_low_protection_isolated"
BEHAVIOUR = [
    ("Base case", "SSP5-8.5, low protection", main_name("ssp585", 5), ISO, "Main"),
    ("Base case", "Present climate", main_name("present", 5), "present_low_protection_isolated", "Present"),
    ("Base case", "SSP5-8.5, high protection", main_name("ssp585", 100), "ssp585_high_protection_isolated", "High"),
    ("Orders", "Supply contracts, no rerouting", "ssp585_low_protection_rerouting_none", ISO, "None"),
    ("Orders", "Equal split over undisrupted suppliers", "ssp585_low_protection_rerouting_equal", ISO, "Equal"),
    ("New suppliers", "No new suppliers", "ssp585_low_protection_backups_none", ISO, "BackupNone"),
    ("New suppliers", "Within 300 km", "ssp585_low_protection_backups_300km", ISO, "BackupNear"),
    ("New suppliers", "After 3 days instead of 14", "ssp585_low_protection_backups_3d", ISO, "BackupFast"),
    ("Coal grades", "Every label a separate input", "ssp585_low_protection_substitution_grade", ISO, "Grade"),
    ("Coal grades", "All coal substitutable (incl. imports)", "ssp585_low_protection_substitution_full", ISO, "Full"),
    ("Mines losing a client", "Nothing sold elsewhere", "ssp585_low_protection_outlet_0", ISO, "OutletNone"),
    ("Mines losing a client", "All lost offtake sold elsewhere", "ssp585_low_protection_outlet_100", ISO, "OutletAll"),
    ("Recovery of flooded mines", "Linear from impact", "ssp585_low_protection_mine_recovery_linear",
     "ssp585_low_protection_mine_recovery_linear_isolated", "RecoveryLinear"),
    ("Recovery of flooded mines", "No output until restored", "ssp585_low_protection_mine_recovery_step",
     "ssp585_low_protection_mine_recovery_step_isolated", "RecoveryStep"),
    ("Downtime", "Linear downtime curve (365 days from 1.05 m)", "ssp585_low_protection_downtime_submitted",
     "ssp585_low_protection_downtime_submitted_isolated", "DowntimeSubmitted"),
    ("Downtime", "Plants stop at any depth (no 1.22 m threshold)", "ssp585_low_protection_no_threshold",
     "ssp585_low_protection_no_threshold_isolated", "NoThreshold"),
    ("Downtime", "Terminals and mines stop at any depth (base 0.3 m)",
     "ssp585_low_protection_no_threshold_terminals_mines",
     "ssp585_low_protection_no_threshold_terminals_mines_isolated", "NoThresholdTM"),
    ("Downtime", "Hazus restoration times from 0.3 m (no access outage) at terminals and mines",
     "ssp585_low_protection_access_hazus", "ssp585_low_protection_access_hazus_isolated", "AccessHazus"),
    ("Downtime", "Terminals and mines stop from 1.22 m, as plants (base 0.3 m)",
     "ssp585_low_protection_threshold_122_terminals_mines",
     "ssp585_low_protection_threshold_122_terminals_mines_isolated", "ThresholdTMPlant"),
    ("Downtime", "Capped at 180 days", "ssp585_low_protection_downtime_cap_180",
     "ssp585_low_protection_downtime_cap_180_isolated", "CapLong"),
    ("Downtime", "Capped at 90 days", "ssp585_low_protection_downtime_cap_90",
     "ssp585_low_protection_downtime_cap_90_isolated", "CapShort"),
    ("Catch-up output", "Catch-up output counts as a gain", "ssp585_low_protection_catch_up_credit", ISO, "CatchUp"),
    ("Recovery of plants and terminals", "Linear from impact", "ssp585_low_protection_power_recovery_linear",
     "ssp585_low_protection_power_recovery_linear_isolated", "PowerLinear"),
    ("Bundles", "Rigid: contracts, separate grades, no new suppliers or sales", "ssp585_low_protection_behaviour_rigid",
     ISO, "Rigid"),
    ("Bundles", "Flexible: all coal, new suppliers after 3 days, all sold", "ssp585_low_protection_behaviour_flexible",
     ISO, "Flexible"),
    ("Bundles", "Fixed rules, equal weights, no seasons", "ssp585_low_protection_behaviour_submitted",
     "ssp585_low_protection_behaviour_submitted_isolated", "Submitted"),
    ("Seasons", "No seasons", "ssp585_low_protection_seasonality_none",
     "ssp585_low_protection_seasonality_none_isolated", "SeasonNone"),
    ("Seasons", "Seasonal demand, no monsoon cap on mines",
     "ssp585_low_protection_seasonality_demand", "ssp585_low_protection_seasonality_demand_isolated", "SeasonDemand"),
    ("Input weights", "Open market: other buyers outside the network", "ssp585_low_protection_input_weights_open",
     ISO, "WeightsOpen"),
    ("Input weights", "Equal weights (no seasons)", "ssp585_low_protection_input_weights_uniform",
     "ssp585_low_protection_seasonality_none_isolated", "WeightsUniform"),
    ("Mines' stocks", "Tight monsoon: dispatch capped at production", "ssp585_low_protection_dispatch_100",
     "ssp585_low_protection_dispatch_100_isolated", "DispatchTight"),
    ("Mines' stocks", "No pithead stocks (mines produce to order)", "ssp585_low_protection_no_pithead",
     "ssp585_low_protection_no_pithead_isolated", "NoPithead"),
    ("Cyclone closures", "No port closures under cyclone warnings", "ssp585_low_protection_no_port_closures",
     "ssp585_low_protection_no_port_closures_isolated", "NoPortClosure"),
    ("Cyclone closures", "No rail closures after cyclones", "ssp585_low_protection_no_cyclone_rail", ISO,
     "NoCycloneRail"),
    ("Coal stocks", "A fifth of the observed stocks", main_name("ssp585", 5, 5), ISO, "StockFive"),
    ("Coal stocks", "Twice the observed stocks", main_name("ssp585", 5, 50), ISO, "StockFifty"),
    ("Coal stocks", "Constant CEA norm (25 days at full load)", "ssp585_low_protection_stocks_norm", ISO,
     "StockNorm"),
    ("Coal stocks", "Observed seasons, no differences between plants", "ssp585_low_protection_stocks_uniform",
     ISO, "StockUniform"),
    ("Cyclones and floods", "Coupling prior k = 0.5", "ssp585_low_protection_coupling_prior_05",
     "ssp585_low_protection_coupling_prior_05_isolated", "CouplingLow"),
    ("Cyclones and floods", "Coupling prior k = 10", "ssp585_low_protection_coupling_prior_10",
     "ssp585_low_protection_coupling_prior_10_isolated", "CouplingHigh"),
    ("Cyclones and floods", "Knutson 5th/10th percentile", "ssp585_low_protection_tc_percentile_low",
     "ssp585_low_protection_tc_percentile_low_isolated", "CyclonesLow"),
    ("Cyclones and floods", "Knutson 90th/95th percentile", "ssp585_low_protection_tc_percentile_high",
     "ssp585_low_protection_tc_percentile_high_isolated", "CyclonesHigh"),
    ("Cyclones and floods", "Cyclone damage x 0.03 (calibrated to Hudhud at Simhadri)",
     "ssp585_low_protection_tc_damage_simhadri", "ssp585_low_protection_tc_damage_simhadri_isolated", "TcDamageLow"),
    ("Upper bound", "Rigid, a fifth of the stocks, no spare capacity, step recovery", "ssp585_low_protection_upper_bound",
     "ssp585_low_protection_upper_bound_isolated", "Upper"),
    ("Rail network", "No rail closures", "ssp585_low_protection_norail", ISO, "NoRail"),
    ("Rail network", "Lines protected to 25 years (base 50)", "ssp585_low_protection_rail_protection_25", ISO,
     "RailWeak"),
    ("Rail network", "Lines protected to 100 years", "ssp585_low_protection_rail_protection_100", ISO, "RailStrong"),
    ("Rail network", "5-day closures (base 10)", "ssp585_low_protection_rail_closure_5", ISO, "RailShort"),
    ("Rail network", "30-day closures (base 10)", "ssp585_low_protection_rail_closure_30", ISO, "RailLong"),
    ("Coastal floods", "No coastal floods (storm surge)", "ssp585_low_protection_no_coastal",
     "ssp585_low_protection_no_coastal_isolated", "NoCoastal"),
    ("Coastal floods", "Coastal segments of 100 km (base 200)", "ssp585_low_protection_coastal_segment_100", ISO,
     "CoastalSegment"),
    ("Rail network", "No seasonal rail lag (congestion)", "ssp585_low_protection_no_rail_lag", ISO, "NoRailLag"),
    ("Rail network", "No transit time (as before)", "ssp585_low_protection_no_transit", ISO, "NoTransit"),
    ("Network topology", "Rewired: same degrees, grades and distance bands", "ssp585_low_protection_network_rewired",
     ISO, "NetRewired"),
    ("Network topology", "Rewired, coarse distance bands", "ssp585_low_protection_network_rewired_coarse", ISO,
     "NetRewiredCoarse"),
    ("Network topology", "25% of the links removed", "ssp585_low_protection_network_drop_25", ISO, "NetDrop"),
    ("Network topology", "25% more links", "ssp585_low_protection_network_add_25", ISO, "NetAdd"),
    ("Flood depth at the asset", "Mean within 1 km (base: maximum within 1.1 km)", "ssp585_low_protection_depth_mean_1000",
     "ssp585_low_protection_depth_mean_1000_isolated", "DepthMean"),
    ("Flood depth at the asset", "Mean within 1 km, present climate", "present_low_protection_depth_mean_1000",
     "present_low_protection_depth_mean_1000_isolated", "DepthMeanPresent"),
    ("Flood depth at the asset", "The asset's own pixel", "ssp585_low_protection_depth_pixel",
     "ssp585_low_protection_depth_pixel_isolated", "DepthPixel"),
]

# Robustness checks (one slide each): key -> (title, groups of BEHAVIOUR rows). Every check changes
# one assumption of the base case (SSP5-8.5, low protection) and reports the loss and the
# supply-chain share against its own counterfactual without links.
ROBUSTNESS = {
    "stocks": ("Coal stocks", ["Coal stocks"]),
    "downtime": ("Downtime after a flood", ["Downtime"]),
    "recovery": ("Recovery shape", ["Recovery of flooded mines", "Recovery of plants and terminals"]),
    "catchup": ("Catch-up output", ["Catch-up output"]),
    "orders": ("Order split", ["Orders"]),
    "suppliers": ("New suppliers", ["New suppliers"]),
    "grades": ("Coal grades", ["Coal grades"]),
    "outlet": ("Sales elsewhere", ["Mines losing a client"]),
    "weights": ("Input weights", ["Input weights"]),
    "seasons": ("Seasons", ["Seasons"]),
    "pithead": ("Mines' stocks", ["Mines' stocks"]),
    "rail": ("Rail network", ["Rail network"]),
    "network": ("Network topology", ["Network topology"]),
    "coastal": ("Coastal floods", ["Coastal floods"]),
    "depth": ("Flood depth at the asset", ["Flood depth at the asset"]),
    "hazard": ("Cyclones and floods", ["Cyclones and floods"]),
    "cyclone": ("Cyclone closures", ["Cyclone closures"]),
    "bundles": ("Bundles of rules", ["Bundles"]),
    "upper": ("Upper bound", ["Upper bound"]),
}
REPLACEMENT_FACTORS = [0.25, 0.5, 1.0, 1.5]


def _summaries(rows: list, keys: list) -> tuple:
    out, missing = [], []
    for key, name in rows:
        if data.available(name) == 0:
            missing.append(name)
            continue
        out.append({**dict(zip(keys, key)), **data.summary(name)})
    return pd.DataFrame(out), missing


def table_protection_scenario() -> tuple:
    rows = [((p, s), main_name(s, p)) for p in PROTECTIONS for s in SCENARIOS]
    return _summaries(rows, ["protection", "scenario"])


def table_tail_composition() -> tuple:
    out, missing = [], []
    for p in PROTECTIONS:
        for s in SCENARIOS:
            name = main_name(s, p)
            if data.available(name) == 0:
                missing.append(name)
                continue
            row = {"protection": p, "scenario": s, "experiment": name, "n_seeds": data.available(name)}
            for q, tag in [(1.0, "mean"), (0.05, "es5"), (0.01, "es1")]:
                part = data.tail_composition(name, q)
                row.update({f"{tag}_{k}": v for k, v in part.items()})
            out.append(row)
    return pd.DataFrame(out), missing


def table_decomposition() -> tuple:
    """Capital damage, direct disruption, supply chain (commercial) and supply chain (rail), per cell of
    the main grid: means and the worst 5% of runs (REVISION_NOTES.md section 19)."""
    out, missing = [], []
    for p, level in PROTECTIONS.items():
        for s in SCENARIOS:
            names = data.twins(s, level)
            absent = [n for n in names if data.available(n) == 0]
            if absent:
                missing.extend(absent)
                continue
            out.append({"protection": p, "scenario": s, **data.decomposition(*names)})
    return pd.DataFrame(out), missing


def tex_decomposition(t: pd.DataFrame) -> str:
    """Per protection level and scenario: capital damage, own downtime, supply chain (commercial, rail), total and
    supply-chain share; all runs and the worst 5% of runs. Losses positive, % of value."""
    def part(r, tag):
        sc = getattr(r, f"{tag}_commercial") + getattr(r, f"{tag}_rail")
        total = getattr(r, f"{tag}_total")
        return " & ".join([f(getattr(r, f"{tag}_capital")), f(getattr(r, f"{tag}_direct")),
                           f(getattr(r, f"{tag}_commercial")), f(getattr(r, f"{tag}_rail")), f(total),
                           f"{f(100 * sc / total, 0)}\\%"])

    lines = []
    for p in PROTECTIONS:
        block = t[t.protection == p]
        for i, r in enumerate(block.itertuples()):
            first = rf"\multirow{{{len(block)}}}{{*}}{{{PROTECTION_LABEL[p]}}}" if i == 0 else ""
            lines.append(f"{first} & {SCENARIO_LABEL[r.scenario]} & {part(r, 'mean')} & {part(r, 'tail')} \\\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def table_adaptation() -> tuple:
    rows = [((st, n), adaptation_name(st, n)) for st in STRATEGIES for n in N_ADAPTED]
    return _summaries(rows, ["strategy", "n_adapted"])


def table_inventory() -> tuple:
    rows = [((i, p), main_name("ssp585", p, i)) for i in INVENTORY for p in PROTECTIONS]
    return _summaries(rows, ["inventory_days", "protection"])


def table_sensitivity() -> tuple:
    out, missing = [], []
    for group, label, name, base in SENSITIVITY:
        if data.available(name) == 0 or data.available(base) == 0:
            missing.append(name)
            continue
        s, b = data.summary(name), data.summary(base)
        out.append({"group": group, "variant": label, "experiment": name, "baseline": base,
                    "scenario": data.parameters(name)["climate_scenario"],
                    "protection": data.parameters(name)["flood_protection"],
                    "n_seeds": s["n_seeds"], "mean": s["mean"], "es1": s["es1"],
                    "baseline_mean": b["mean"], "baseline_es1": b["es1"],
                    "mean_change": s["mean"] / b["mean"] - 1, "es1_change": s["es1"] / b["es1"] - 1})
    return pd.DataFrame(out), missing


def table_behaviour() -> tuple:
    out, missing = [], []
    for group, label, name, iso, _ in BEHAVIOUR:
        if data.available(name) == 0 or data.available(iso) == 0:
            missing.append(name)
            continue
        out.append({"group": group, "variant": label, **data.network_effect(name, iso)})
    return pd.DataFrame(out), missing


def table_replacement_value() -> tuple:
    """Supply-chain share if replacement values were a multiple of the benchmark values.
    Capital damage scales with the replacement value and is the same with and without
    links, so the supply-chain loss is unchanged and only the total changes."""
    name, iso = main_name("ssp585", 5), ISO
    if data.available(name) == 0 or data.available(iso) == 0:
        return pd.DataFrame(), [name]
    linked, isolated = data.portfolio(name), data.portfolio(iso)
    seeds = linked.index.intersection(isolated.index)
    linked, isolated = linked.loc[seeds], isolated.loc[seeds]
    effect = linked.loss - isolated.loss
    rows = []
    for k in REPLACEMENT_FACTORS:
        loss = linked.loss + (k - 1) * linked.replacement
        worst = loss <= loss.quantile(0.05)
        rows.append({"factor": k, "n_seeds": len(seeds), "mean": loss.mean(), "effect": effect.mean(),
                     "capital_share": (k * linked.replacement).mean() / loss.mean(),
                     "share": effect.mean() / loss.mean(), "share_tail": effect[worst].mean() / loss[worst].mean()})
    return pd.DataFrame(rows), []


# ----------------------------------------------------------------------------- LaTeX
def esc(text) -> str:
    """Escape LaTeX special characters in a label cell (e.g. "25% of the links removed")."""
    return str(text).replace("%", "\\%").replace("&", "\\&")


def f(x, digits=2) -> str:
    return "--" if pd.isna(x) else f"{x:.{digits}f}"


def ci(lo, hi, digits=2) -> str:
    return f"[{f(lo, digits)}, {f(hi, digits)}]"


def stats_cells(r) -> str:
    return " & ".join([f(r["mean"]), f(r["median"]), f(r.q5), f(r.q1), f(r.es1),
                       ci(r.q5_lo, r.q5_hi), ci(r.q1_lo, r.q1_hi)])


def tex_protection_scenario(t: pd.DataFrame) -> str:
    lines = []
    for p in PROTECTIONS:
        block = t[t.protection == p]
        for i, (_, r) in enumerate(block.iterrows()):
            first = rf"\multirow{{{len(block)}}}{{*}}{{{PROTECTION_LABEL[p]}}}" if i == 0 else ""
            lines.append(f"{first} & {SCENARIO_LABEL[r.scenario]} & {stats_cells(r)} \\\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def tex_tail_composition(t: pd.DataFrame) -> str:
    lines = []
    for p in PROTECTIONS:
        block = t[t.protection == p]
        for i, (_, r) in enumerate(block.iterrows()):
            first = rf"\multirow{{{len(block)}}}{{*}}{{{PROTECTION_LABEL[p]}}}" if i == 0 else ""
            lines.append(f"{first} & {SCENARIO_LABEL[r.scenario]} & {f(r.mean_loss)} & {f(100 * r.mean_sc_share, 0)}\\% & "
                         f"{f(r.es1_loss)} & {f(r.es1_direct)} & {f(r.es1_supply_chain)} & "
                         f"{f(100 * r.es1_sc_share, 0)}\\% \\\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def tex_adaptation(t: pd.DataFrame) -> str:
    lines = []
    for st in PAPER_STRATEGIES + ["own_loss", "systemic_loss"]:  # trained rankings: SI and main text (2026-12-01)
        block = t[t.strategy == st]
        for i, (_, r) in enumerate(block.iterrows()):
            first = rf"\multirow{{{len(block)}}}{{=}}{{{STRATEGY_LABEL[st]}}}" if i == 0 else ""  # = : wraps in a p column
            lines.append(f"{first} & {r.n_adapted} & {stats_cells(r)} \\\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def tex_inventory(t: pd.DataFrame) -> str:
    lines = []
    for inv in INVENTORY:
        block = t[t.inventory_days == inv]
        for i, (_, r) in enumerate(block.iterrows()):
            first = rf"\multirow{{{len(block)}}}{{*}}{{{STOCK_LABEL[inv]}}}" if i == 0 else ""
            lines.append(f"{first} & {PROTECTION_LABEL[r.protection]} & {stats_cells(r)} \\\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def tex_sensitivity(t: pd.DataFrame) -> str:
    lines = []
    for _, r in t.iterrows():
        lines.append(f"{esc(r.group)} & {esc(r.variant)} & {SCENARIO_LABEL[r.scenario]}, {PROTECTION_LABEL[r.protection]} & "
                     f"{f(r.baseline_mean)} & {f(r['mean'])} & {f(100 * r.mean_change, 0)}\\% & "
                     f"{f(r.baseline_es1)} & {f(r.es1)} & {f(100 * r.es1_change, 0)}\\% \\\\")
    return "\n".join(lines) + "\n"


def tex_network(t: pd.DataFrame) -> str:
    lines = []
    for r in t.itertuples():
        lines.append(f"{esc(r.label)} & {f(100 * r.shared_with_observed, 0)}\\% & {f(r.median_km, 0)} & "
                     f"{f(100 * r.share_below_25km, 0)}\\% & {f(r.max_out_degree, 0)} & {f(-r.mean)} & "
                     f"{f(100 * r.share, 0)}\\% {ci(100 * r.share_lo, 100 * r.share_hi, 0)} & "
                     f"{f(100 * r.share_tail, 0)}\\% & "
                     + ("--" if pd.isna(r.share_net_p5) else f"{f(100 * r.share_net_p5, 0)}--{f(100 * r.share_net_p95, 0)}\\%")
                     + " \\\\")
    return "\n".join(lines) + "\n"


def tex_network_adaptation(t: pd.DataFrame) -> str:
    lines = []
    for r in t.itertuples():
        cells = " & ".join(f"{f(-getattr(r, f'mean_{st}'))} & {f(-getattr(r, f'es1_{st}'))}"
                           for st in ["None"] + PAPER_STRATEGIES)
        lines.append(f"{esc(r.label)} & {cells} & {f(100 * r.wins_mean, 0)}\\% & {f(100 * r.wins_tail, 0)}\\% \\\\")
    return "\n".join(lines) + "\n"


def tex_behaviour(t: pd.DataFrame) -> str:
    lines, group = [], None
    for r in t.itertuples():
        first = r.group != group
        if first and group is not None:
            lines.append(r"\midrule")
        group = r.group
        lines.append(f"{esc(r.group) if first else ''} & {esc(r.variant)} & {f(r.mean)} & {f(r.effect)} & "
                     f"{f(100 * r.share, 0)}\\% & {ci(100 * r.share_lo, 100 * r.share_hi, 0)} & "
                     f"{f(100 * r.share_tail, 0)}\\% & {f(100 * r.label_share, 0)}\\% \\\\")
    return "\n".join(lines) + "\n"


def group_slug(group: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_")


def tex_behaviour_group(t: pd.DataFrame) -> str:
    """Rows of one group of `tableS_behaviour` (variant column first, no group column)."""
    return "\n".join(f"{esc(r.variant)} & {f(r.mean)} & {f(r.effect)} & {f(100 * r.share, 0)}\\% & "
                     f"{ci(100 * r.share_lo, 100 * r.share_hi, 0)} & {f(100 * r.share_tail, 0)}\\% & "
                     f"{f(100 * r.label_share, 0)}\\% \\\\" for r in t.itertuples()) + "\n"


def write_behaviour_groups(t: pd.DataFrame) -> None:
    """One file per group (tableS_behaviour_<group>.tex), for the robustness supplement."""
    for group in dict.fromkeys(t.group):
        (paths.TABLES / f"tableS_behaviour_{group_slug(group)}.tex").write_text(
            tex_behaviour_group(t[t.group == group]))


def tex_replacement_value(t: pd.DataFrame) -> str:
    return "\n".join(f"{r.factor:g} & {f(r.mean)} & {f(100 * r.capital_share, 0)}\\% & {f(r.effect)} & "
                     f"{f(100 * r.share, 0)}\\% & {f(100 * r.share_tail, 0)}\\% \\\\" for r in t.itertuples()) + "\n"


# Alternative networks (referee 2.1; prisk.network): variant -> (label, experiment prefix, macro)
NETWORKS = {
    "observed": ("Observed (reconstructed)", None, "Observed"),
    "rewired": ("Rewired, fine distance bands", "ssp585_low_protection_network_rewired", "Rewired"),
    "rewired_coarse": ("Rewired, coarse distance bands", "ssp585_low_protection_network_rewired_coarse", "RewiredCoarse"),
    "drop": ("25% of the links removed", "ssp585_low_protection_network_drop_25", "Drop"),
    "add": ("25% more links", "ssp585_low_protection_network_add_25", "Add"),
}
NETWORK_STRATEGIES = ["None", "random", "highest_exposure", "highest_degree", "own_loss", "systemic_loss"]


def network_experiment(variant: str, strategy: str = "None") -> str:
    """Experiment of a network variant and adaptation strategy (100 assets adapted)."""
    if variant == "observed":
        return main_name("ssp585", 5) if strategy == "None" else adaptation_name(strategy, 100)
    prefix = NETWORKS[variant][1]
    return prefix if strategy == "None" else f"{prefix}_{strategy}_100"


def table_network() -> tuple:
    """Per network variant: statistics of the ensemble (100 draws) and the supply-chain share, overall
    and across the networks of the ensemble."""
    out, missing = [], []
    for variant, (label, _, _) in NETWORKS.items():
        name = network_experiment(variant)
        if data.available(name) == 0 or data.available(ISO) == 0:
            missing.append(name)
            continue
        effect = data.network_effect(name, ISO)
        spread = data.network_spread(name, ISO)
        out.append({"variant": variant, "label": label, **data.network_ensemble(variant),
                    **{k: effect[k] for k in ("n_seeds", "mean", "share", "share_lo", "share_hi", "share_tail")},
                    **spread})
    return pd.DataFrame(out), missing


def table_network_adaptation() -> tuple:
    """Adaptation (100 assets) on every network variant: mean loss and ES1 per strategy, and the share of
    the networks of the ensemble on which network-informed (degree) protection beats exposure-based."""
    out, missing = [], []
    for variant, (label, _, _) in NETWORKS.items():
        names = {st: network_experiment(variant, st) for st in NETWORK_STRATEGIES}
        absent = [n for n in names.values() if data.available(n) == 0]
        if absent:
            missing.extend(absent)
            continue
        row = {"variant": variant, "label": label, "n_seeds": min(data.available(n) for n in names.values())}
        for st, n in names.items():
            s = data.summary(n)
            row[f"mean_{st}"], row[f"es1_{st}"] = s["mean"], s["es1"]
        row.update(data.paired_wins(names["highest_degree"], names["highest_exposure"]))
        out.append(row)
    return pd.DataFrame(out), missing


def table_adapted_profile() -> tuple:
    """Who each strategy protects (100 assets, SSP5-8.5, observed network) and the loss avoided per
    USD of replacement value protected: a proxy for cost-effectiveness if protection costs scale
    with asset value (referee 2.2; protection costs themselves are out of scope)."""
    out, missing = [], []
    base = main_name("ssp585", 5)
    for st in STRATEGIES:
        name = adaptation_name(st, 100)
        if data.available(name) == 0 or data.available(base) == 0:
            missing.append(name)
            continue
        row = data.adapted_profile(st, 100)
        runs, none = data.portfolio(name), data.portfolio(base)
        avoided = (runs.loss.mean() - none.loss.mean()) / 100 * none.value.mean()  # USD
        row["n_seeds"] = len(runs)
        row["loss_avoided_pp"] = runs.loss.mean() - none.loss.mean()
        row["avoided_per_usd"] = avoided / (row["replacement_bn"] * 1e9) if row["replacement_bn"] else np.nan
        out.append(row)
    return pd.DataFrame(out), missing


def tex_adapted_profile(t: pd.DataFrame) -> str:
    lines = []
    for r in t[t.strategy.isin(PAPER_STRATEGIES)].itertuples():
        lines.append(f"{STRATEGY_LABEL[r.strategy]} & {f(r.plants, 0)} & {f(r.mines, 0)} & {f(r.terminals, 0)} & "
                     f"{f(r.plant_mw_mean, 0)} & {f(r.replacement_bn, 1)} & {f(r.depth_1000)} & {f(r.degree, 1)} & "
                     f"{f(r.coal_india, 0)} & {f(r.ntpc, 0)} & {f(r.loss_avoided_pp)} & {f(100 * r.avoided_per_usd, 1)} \\\\")
    return "\n".join(lines) + "\n"


def tex_adapted_profile_slide(t: pd.DataFrame) -> str:
    lines = []
    for r in t.itertuples():
        lines.append(f"{STRATEGY_LABEL[r.strategy]} & {f(r.plants, 0)} & {f(r.mines, 0)} & {f(r.terminals, 0)} & "
                     f"{f(r.replacement_bn, 1)} & {f(r.degree, 1)} & {f(r.loss_avoided_pp)} & {f(100 * r.avoided_per_usd, 1)} \\\\")
    return "\n".join(lines) + "\n\\bottomrule\n"  # \input cannot be followed by a rule in a tabular


SLIDE_TEX = {"tableS_adapted_profile": tex_adapted_profile_slide}


TABLES = {
    "table1_protection_scenario": (table_protection_scenario, tex_protection_scenario),
    "table2_tail_composition": (table_tail_composition, tex_tail_composition),
    "table2b_decomposition": (table_decomposition, tex_decomposition),
    "table3_adaptation": (table_adaptation, tex_adaptation),
    "table4_inventory": (table_inventory, tex_inventory),
    "tableS_sensitivity": (table_sensitivity, tex_sensitivity),
    "tableS_behaviour": (table_behaviour, tex_behaviour),
    "tableS_replacement_value": (table_replacement_value, tex_replacement_value),
    "tableS_network": (table_network, tex_network),
    "tableS_network_adaptation": (table_network_adaptation, tex_network_adaptation),
    "tableS_adapted_profile": (table_adapted_profile, tex_adapted_profile),
    "tableS_conclusions": (lambda: _conclusions().table_conclusions(), lambda t: _conclusions().tex_conclusions(t)),
}


def _conclusions():
    from analysis import conclusions  # imports this module

    return conclusions


SCENARIO_MACRO = {"present": "Present", "ssp126": "SspOne", "ssp585": "SspFive"}
PROTECTION_MACRO = {5: "Low", 25: "Medium", 100: "High"}
STRATEGY_MACRO = {"random": "Random", "highest_exposure": "Exposure", "highest_degree": "Degree", "own_loss": "OwnLoss",
                  "systemic_loss": "Systemic"}
COUNT_MACRO = {0: "Zero", 50: "Fifty", 100: "Hundred", 150: "OneFifty", 200: "TwoHundred", 250: "TwoFifty"}


def numbers(tables: dict) -> str:
    """LaTeX macros with the key numbers, for the slides (\\input{results/tables/numbers.tex})."""
    lines = ["% Generated by `python -m analysis.tables`; do not edit."]

    def put(name, value, digits=2):
        lines.append(f"\\newcommand{{\\{name}}}{{{f(value, digits)}}}")

    lines.append(f"\\newcommand{{\\nExperiments}}{{{len(data.config()['experiments'])}}}")
    for key, value in data.network_facts().items():
        lines.append(f"\\newcommand{{\\net{key.title().replace('_', '')}}}{{{value}}}")

    t = tables.get("table1_protection_scenario")
    if t is not None:
        for r in t.itertuples():
            put("mean" + SCENARIO_MACRO[r.scenario] + PROTECTION_MACRO[r.protection], r.mean)
            put("esOne" + SCENARIO_MACRO[r.scenario] + PROTECTION_MACRO[r.protection], r.es1)
        lines.append(f"\\newcommand{{\\nSeeds}}{{{int(t.n_seeds.min())}}}")
    t = tables.get("table2_tail_composition")
    if t is not None:
        for r in t.itertuples():
            put("scShare" + SCENARIO_MACRO[r.scenario] + PROTECTION_MACRO[r.protection], 100 * r.mean_sc_share, 0)
            put("scShareEsOne" + SCENARIO_MACRO[r.scenario] + PROTECTION_MACRO[r.protection], 100 * r.es1_sc_share, 0)
    t = tables.get("table2b_decomposition")
    if t is not None:
        for r in t.itertuples():
            cell = SCENARIO_MACRO[r.scenario] + PROTECTION_MACRO[r.protection]
            for part in ("capital", "direct", "commercial", "rail", "total", "normal"):
                put(f"dec{part.title()}{cell}", getattr(r, f"mean_{part}"))
                put(f"decTail{part.title()}{cell}", getattr(r, f"tail_{part}"))
            sc = r.mean_commercial + r.mean_rail
            put(f"decRailShare{cell}", 100 * r.mean_rail / sc if sc else float("nan"), 0)
            put(f"decScShare{cell}", 100 * sc / r.mean_total if r.mean_total else float("nan"), 0)
            tail_sc = r.tail_commercial + r.tail_rail
            put(f"decTailScShare{cell}", 100 * tail_sc / r.tail_total if r.tail_total else float("nan"), 0)
            # lost output (all but capital damage) as a share of the loss, against documented flood losses
            put(f"decLostOutputShare{cell}", 100 * (1 - r.mean_capital / r.mean_total) if r.mean_total else float("nan"), 0)
    t = tables.get("table3_adaptation")
    if t is not None:
        for r in t.itertuples():
            put("adapt" + STRATEGY_MACRO[r.strategy] + COUNT_MACRO[r.n_adapted], r.mean)
            put("adaptEsOne" + STRATEGY_MACRO[r.strategy] + COUNT_MACRO[r.n_adapted], r.es1)
    t = tables.get("table4_inventory")
    if t is not None:  # coal stocks: Fifth (0.2x observed), Observed, Twice (2x)
        stock = {5: "Fifth", 25: "Observed", 50: "Twice"}
        for r in t.itertuples():
            put("stock" + stock[r.inventory_days] + PROTECTION_MACRO[r.protection], r.mean)
            put("stockEsOne" + stock[r.inventory_days] + PROTECTION_MACRO[r.protection], r.es1)
        means = {(r.inventory_days, r.protection): r.mean for r in t.itertuples()}
        for p in PROTECTIONS:  # reduction of the mean loss with twice the observed stocks, in %
            if (50, p) in means and (25, p) in means:
                put("stockTwiceMeanCut" + PROTECTION_MACRO[p], 100 * (1 - means[(50, p)] / means[(25, p)]), 0)
    t = tables.get("tableS_network")
    if t is not None:
        for r in t.itertuples():
            m = NETWORKS[r.variant][2]
            put("netShared" + m, 100 * r.shared_with_observed, 0)
            put("netMedianKm" + m, r.median_km, 0)
            put("netScLow" + m, 100 * r.share_net_p5, 0)
            put("netScHigh" + m, 100 * r.share_net_p95, 0)
            put("netSc" + m, 100 * r.share, 0)
        alt = t[t.variant != "observed"]
        if len(alt):
            put("netScAltMin", 100 * alt.share.min(), 0)
            put("netScAltMax", 100 * alt.share.max(), 0)
    t = tables.get("tableS_network_adaptation")
    if t is not None:
        for r in t.itertuples():
            m = NETWORKS[r.variant][2]
            put("netWins" + m, 100 * r.wins_mean, 0)
            put("netWinsTail" + m, 100 * r.wins_tail, 0)
            for st in NETWORK_STRATEGIES[1:]:
                put("netGain" + STRATEGY_MACRO[st] + m, getattr(r, f"mean_{st}") - r.mean_None)
    t = tables.get("tableS_behaviour")
    if t is not None:
        macro = {name: m for _, _, name, _, m in BEHAVIOUR}
        for r in t.itertuples():
            m = macro[r.experiment]
            put("sc" + m, 100 * r.share, 0)
            put("scTail" + m, 100 * r.share_tail, 0)
            put("scBd" + m, 100 * r.share_of_business_disruption, 0)
            put("scLabel" + m, 100 * r.label_share, 0)
            put("loss" + m, r.mean)
            put("lossAbs" + m, -r.mean)  # positive: loss in % of value
            put("effect" + m, r.effect)
        put("scVariantMin", 100 * t.share.min(), 0)
        put("scVariantMax", 100 * t.share.max(), 0)
    t = tables.get("tableS_adapted_profile")
    if t is not None:  # loss avoided per USD of replacement value protected (100 assets), in %
        t = t[t.strategy.isin(PAPER_STRATEGIES)]
        for r in t.itertuples():
            put("perUsd" + STRATEGY_MACRO[r.strategy], 100 * r.avoided_per_usd, 0)
        others = t[t.strategy != "highest_exposure"].avoided_per_usd
        if len(others):
            put("perUsdOthersMin", 100 * others.min(), 0)
            put("perUsdOthersMax", 100 * others.max(), 0)
    if all(data.available(n) for n in (main_name("ssp585", 5), ISO)):
        from analysis import tail

        r = tail.runs(main_name("ssp585", 5), ISO)
        put("tailRatioDirect", tail.tail_ratio(r.direct))
        put("tailRatioSc", tail.tail_ratio(r.supply_chain))
        put("tailCorr", r.direct.corr(r.supply_chain, method="spearman"))
        worst_total = set(r.index[r.total >= r.total.quantile(0.95)])
        worst_sc = set(r.index[r.supply_chain >= r.supply_chain.quantile(0.95)])
        lines.append(f"\\newcommand{{\\tailOverlap}}{{{len(worst_total & worst_sc)}}}")
        lines.append(f"\\newcommand{{\\tailWorstRuns}}{{{len(worst_sc)}}}")
    medium = (main_name("ssp585", 25), "ssp585_medium_protection_isolated")  # the main text's reference case
    if all(data.available(n) for n in medium):
        from analysis import tail

        r = tail.runs(*medium)
        put("tailRatioDirectMedium", tail.tail_ratio(r.direct))
        put("tailRatioScMedium", tail.tail_ratio(r.supply_chain))
    from analysis import tail as tail_module

    exposure = tail_module.exposure_by_degree()
    for degree, macro in [("1", "One"), ("2-3", "Few"), ("4-10", "Many"), (">10", "Hub")]:
        lines.append(f"\\newcommand{{\\suppliers{macro}}}{{{int(exposure.loc[degree, 'suppliers'])}}}")
        put("flooded" + macro, 100 * exposure.loc[degree, "flooded_1000yr"], 0)
    from prisk import paths as prisk_paths

    if prisk_paths.RAIL_ROUTES.exists():
        from analysis import rail_example as ex

        affected = ex.affected_plants(ex.chokepoint_basin())
        lines.append(f"\\newcommand{{\\railExamplePlants}}{{{len(affected)}}}")
        lines.append(f"\\newcommand{{\\railExampleCut}}{{{int((affected.cut == affected.links).sum())}}}")
        own = affected.loc[ex.PLANT]
        lines.append(f"\\newcommand{{\\railExampleOwnCut}}{{{int(own.cut)}}}")
        lines.append(f"\\newcommand{{\\railExampleOwnLinks}}{{{int(own.links)}}}")
        for macro, kw in [("Base", {}), ("Long", dict(closure_days=30)), ("Low", dict(inventory_days=5)),
                          ("LowLong", dict(inventory_days=5, closure_days=30)),
                          ("Rigid", dict(inventory_days=5, closure_days=30, rerouting=False))]:
            out = ex.replay(**kw).plant
            put("railLost" + macro, (100 - out).clip(lower=0).sum() / 100, 1)
    t = tables.get("tableS_conclusions")
    if t is not None:
        lines.extend(_conclusions().numbers(t))
    t = tables.get("tableS_replacement_value")
    if t is not None:
        names = {0.25: "Quarter", 0.5: "Half", 1.0: "One", 1.5: "OneHalf"}
        for r in t.itertuples():
            put("scReplacement" + names[r.factor], 100 * r.share, 0)
            put("capitalShare" + names[r.factor], 100 * r.capital_share, 0)
    return "\n".join(lines) + "\n"


def build(only=None) -> dict:
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    built = {}
    for name, (make, tex) in TABLES.items():
        if only and name not in only:
            continue
        table, missing = make()
        if missing:
            print(f"{name}: no results yet for {len(missing)} experiment(s): {', '.join(missing)}")
        if table.empty:
            continue
        table.to_csv(paths.TABLES / f"{name}.csv", index=False)
        (paths.TABLES / f"{name}.tex").write_text(tex(table))
        if name == "tableS_behaviour":
            write_behaviour_groups(table)
        if name in SLIDE_TEX:
            (paths.TABLES / f"{name}_slide.tex").write_text(SLIDE_TEX[name](table))
        seeds = table.n_seeds.unique()
        print(f"{name}: {len(table)} rows, n_seeds {sorted(int(s) for s in seeds)}")
        built[name] = table
    if not only:
        (paths.TABLES / "numbers.tex").write_text(numbers(built))
    return built


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    np.set_printoptions(suppress=True)
    tables = build(sys.argv[1:] or None)
    for name, table in tables.items():
        print(f"\n== {name}")
        print(table.drop(columns=[c for c in table.columns if c.endswith(("_lo", "_hi"))]).round(3).to_string(index=False))
