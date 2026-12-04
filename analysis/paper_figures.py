"""The four figures of the main text, combined and sized for Nature Climate Change (183 mm wide).

    python -m analysis.paper_figures            # all four, and results/tables/figure_numbers.tex
    python -m analysis.paper_figures fig2       # one

fig1: the network and its flood exposure (left) and the modelling chain (right).
fig2: loss by climate and protection, split into capital damage, own downtime and supply-chain loss (all runs and
      the worst 5%), and the supply-chain share along the loss distribution.
fig3: where the loss lands: direct and supply-chain loss per asset (maps) and per asset type (SSP5-8.5, 25-yr).
fig4: protection strategies (mean and worst 1% of runs), the assets each strategy protects first, coal stocks.

Same palette as analysis/figures.py; Arial (Nature's house font) where installed, else Open Sans.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from analysis import data, style
from analysis.figures import _have, base_map, save
from analysis.style import (
    ASSET_COLOUR,
    ASSET_LABEL,
    CM,
    GREY,
    MID,
    NAVY,
    PALE,
    RED,
    TEXT,
)
from analysis.tables import INVENTORY, PROTECTIONS, SCENARIOS, main_name
from prisk import paths

W = 18.0 * CM  # Nature Climate Change: at most 180 mm wide
SHORT = {"present": "Present", "ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}
LEVEL = {5: "5-yr", 25: "25-yr", 100: "100-yr"}
CAPITAL, DOWNTIME, SUPPLY = "#C4C8CF", "#9CB0CF", NAVY  # loss components, the same in every figure
FS, SMALL = 6.5, 5.8


def setup():
    from matplotlib import font_manager

    style.setup()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ["Arial", "Helvetica", "Liberation Sans", "Open Sans"] if f in installed)
    plt.rcParams.update({
        "font.family": family, "font.size": FS,
        "axes.labelsize": FS, "axes.titlesize": 7, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    })


def letter(fig, x, y, text, title=""):
    fig.text(x, y, text, fontsize=8, fontweight="bold", color=TEXT, va="top")
    if title:
        fig.text(x + 0.022, y - 0.002, title, fontsize=7, color=TEXT, va="top")


# asset types in fig 1: plants navy circles, mines muted brown squares, terminals red triangles
ASSET_C = {**ASSET_COLOUR, "mine": "#8C6D3F"}
ASSET_MARK = {"power": "o", "mine": "s", "terminal": "^"}


# ============================================================================= fig 1
def _box(ax, x, y, w, h, fc, ec="none", lw=0.0, r=0.012, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def _arrow(ax, a, b, colour=GREY, lw=0.8, style="-|>", ls="-", rad=0.0, z=2, ms=6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=colour, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def schema(bx):
    """The mechanism of the model: suppliers, rail, plant stocks, generation, orders and shocks."""
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    mine_c, term_c, plant_c = "#ECECEC", "#F7DEDB", "#DCE4F0"
    stock_y = {}
    for y0, fc, title, src, colour in [(0.58, mine_c, "Coal mine", "Extraction", TEXT),
                                       (0.24, term_c, "Coal terminal", "Imports", RED)]:
        _box(bx, 0.0, y0, 0.25, 0.25, fc)
        bx.text(0.015, y0 + 0.225, title, fontsize=6, fontweight="bold", color=TEXT, va="top")
        _box(bx, 0.02, y0 + 0.03, 0.095, 0.11, "white", ec=GREY, lw=0.4, r=0.008, z=2)
        bx.text(0.0675, y0 + 0.085, src, fontsize=5.0, ha="center", va="center", color=TEXT, zorder=3)
        _box(bx, 0.145, y0 + 0.03, 0.085, 0.11, "white", ec=GREY, lw=0.4, r=0.008, z=2)
        bx.text(0.1875, y0 + 0.085, "Stock", fontsize=5.0, ha="center", va="center", color=TEXT, zorder=3)
        _arrow(bx, (0.117, y0 + 0.085), (0.143, y0 + 0.085), lw=0.6, ms=4)
        stock_y[title] = y0 + 0.085
    # plant
    _box(bx, 0.55, 0.24, 0.27, 0.59, plant_c)
    bx.text(0.565, 0.805, "Power plant", fontsize=6, fontweight="bold", color=TEXT, va="top")
    _box(bx, 0.575, 0.50, 0.22, 0.13, "white", ec=GREY, lw=0.4, r=0.008, z=2)
    bx.text(0.685, 0.565, "Coal stock\n(seasonal target)", fontsize=5.0, ha="center", va="center", color=TEXT,
            zorder=3, linespacing=1.1)
    _box(bx, 0.575, 0.28, 0.22, 0.13, "white", ec=GREY, lw=0.4, r=0.008, z=2)
    bx.text(0.685, 0.345, "Generation\n(fixed coal recipe)", fontsize=5.0, ha="center", va="center", color=TEXT,
            zorder=3, linespacing=1.1)
    _arrow(bx, (0.685, 0.498), (0.685, 0.412), lw=0.6, ms=4)
    _box(bx, 0.865, 0.295, 0.13, 0.10, "#EEF1F6", ec=GREY, lw=0.4, r=0.008)
    bx.text(0.93, 0.345, "Grid", fontsize=5.0, ha="center", va="center", color=TEXT, zorder=3)
    _arrow(bx, (0.797, 0.345), (0.863, 0.345), lw=0.7)
    # rail deliveries
    _arrow(bx, (0.232, stock_y["Coal mine"]), (0.573, 0.585), colour=MID, lw=1.8, ms=7)
    _arrow(bx, (0.232, stock_y["Coal terminal"]), (0.573, 0.545), colour=MID, lw=1.8, ms=7)
    bx.text(0.42, 0.405, "closed while\na basin on the\nroute floods", fontsize=5.0, color=TEXT, ha="left",
            va="top", linespacing=1.1)
    # orders
    _arrow(bx, (0.548, 0.79), (0.255, 0.79), colour=TEXT, lw=0.55, ls=(0, (3, 2)), ms=5)
    _arrow(bx, (0.548, 0.27), (0.255, 0.27), colour=TEXT, lw=0.55, ls=(0, (3, 2)), ms=5)
    bx.text(0.40, 0.80, "daily orders", fontsize=5.0, color=TEXT, ha="center", va="bottom")
    bx.text(0.40, 0.26, "daily orders", fontsize=5.0, color=TEXT, ha="center", va="top")
    bx.text(0.0, 0.92, "Orders go to suppliers with spare capacity, backup suppliers and other coal grades "
            "when a supplier fails", fontsize=5.0, color=TEXT, va="center")
    # hazard note and valuation strip
    bx.text(0.0, 0.135, "Flood or cyclone: capital damage and downtime at the asset; closures of rail lines "
            "and ports", fontsize=5.0, color=TEXT, va="center")
    _box(bx, 0.0, 0.0, 1.0, 0.08, "#EEF1F6")
    bx.text(0.5, 0.04, "Output → ten-year cash flows → loss in value.  Supply-chain loss = with − without links, "
            "same hazards", fontsize=5.0, color=TEXT, ha="center", va="center")


def rail_panels(fig, map_rect, line_rect):
    from analysis import rail_example as ex
    from prisk.experiment import _basins

    basin = ex.chokepoint_basin()
    routes = ex.routes()
    pos = data.assets().drop_duplicates("asset_id").set_index("asset_id")
    mine = routes[(routes.client == ex.PLANT) & routes.linked]
    others = ex.affected_plants(basin).index.difference([ex.PLANT])
    other_routes = routes[routes.client.isin(others) & routes.linked & (routes["mode"] == "rail")]
    crossed = {int(b) for bs in mine.basins for b in bs}
    basins = _basins()
    ax = fig.add_axes(map_rect)
    base_map(ax)
    basins[basins.HYBAS_ID.isin(crossed)].plot(ax=ax, color=PALE, edgecolor="white", linewidth=0.3, zorder=0.5)
    basins[basins.HYBAS_ID == basin].plot(ax=ax, color=RED, alpha=0.4, edgecolor=RED, linewidth=0.5, zorder=0.6)
    for r in other_routes.itertuples():
        ax.plot(r.lon, r.lat, color=GREY, alpha=0.35, lw=0.4, zorder=1)
    for r in mine[mine["mode"] == "rail"].itertuples():
        ax.plot(r.lon, r.lat, color=NAVY, alpha=0.8, lw=0.8, zorder=2)
    sup = pos.loc[mine.supplier]
    ax.scatter(sup.longitude, sup.latitude, s=8, marker=ASSET_MARK["mine"], color=ASSET_C["mine"], edgecolor="white",
               linewidth=0.3, zorder=3)
    p = pos.loc[ex.PLANT]
    ax.scatter([p.longitude], [p.latitude], s=26, color=NAVY, edgecolor="white", linewidth=0.5, zorder=4)
    ax.set_xlim(77.0, 88.0)
    ax.set_ylim(12.8, 23.5)
    ax.set_aspect(1 / np.cos(np.radians(18)))
    ax.text(p.longitude + 0.4, p.latitude, "Plant\n(800 MW)", fontsize=5.0, va="center", color=TEXT)
    ax.text(82.4, 16.0, "flooded\nbasin", fontsize=5.0, color=TEXT, va="top")
    ax.text(85.2, 21.9, "its mines", fontsize=5.0, va="bottom", color=TEXT)
    ax.text(77.2, 23.2, "grey: routes of other plants\nthrough the basin", fontsize=5.0, color=TEXT, va="top")

    lx = fig.add_axes(line_rect)
    days = np.arange(ex.DAYS)
    lx.axvspan(0, 10, color=PALE, lw=0, zorder=0)
    lx.axvspan(10, 30, color=PALE, alpha=0.45, lw=0, zorder=0)
    lx.text(1, 103, "line closed", fontsize=5.0, color=TEXT, va="bottom")
    for label, kw, colour, ls in [("observed stocks, 10-day closure", dict(), NAVY, "-"),
                                  ("observed stocks, 30-day closure", dict(closure_days=30), MID, "--"),
                                  ("0.2× stocks, 30-day closure", dict(inventory_days=5, closure_days=30), RED, "--")]:
        out = ex.replay(**kw).plant
        lx.plot(days - ex.FLOOD_DAY, out.rolling(7, center=True, min_periods=1).mean().to_numpy(), color=colour,
                ls=ls, lw=1.0, label=label)
    lx.set_xlim(-5, 60)
    lx.set_ylim(-5, 115)
    lx.set_xlabel("Days after the flood")
    lx.set_ylabel("Plant output (% of normal)")
    lx.legend(loc="lower right", fontsize=5.0, handlelength=1.8, labelspacing=0.3)


def fig1():
    assets = data.assets()
    links = data.supply_chain_links()
    sc = assets[assets.in_supply_chain].drop_duplicates("asset_id")
    pos = sc.set_index("asset_id")[["longitude", "latitude"]]

    fig = plt.figure(figsize=(W, 12.4 * CM))
    # ---------------------------------------------------------------- a: the network
    ax = fig.add_axes([0.0, 0.07, 0.44, 0.86])
    base_map(ax)
    ax.set_anchor("N")
    seg = links.join(pos, on="client").join(pos, on="supplier", rsuffix="_s").dropna()
    for s in seg.itertuples():
        ax.plot([s.longitude, s.longitude_s], [s.latitude, s.latitude_s], color=MID, alpha=0.16, lw=0.35, zorder=1)
    for kind, size in [("mine", 5), ("terminal", 8), ("power", 8)]:
        sub = sc[sc.type == kind]
        ax.scatter(sub.longitude, sub.latitude, s=size + sub.degree.clip(upper=30) * 0.6, marker=ASSET_MARK[kind],
                   color=ASSET_C[kind], edgecolor="white", linewidth=0.25, zorder=3)
    handles = [Line2D([], [], marker=ASSET_MARK[k], ls="", ms=3.6, mfc=ASSET_C[k], mec="white", mew=0.3,
                      label=f"{ASSET_LABEL[k]} ({int((sc.type == k).sum())})")
               for k in ["power", "mine", "terminal"]]
    handles += [Line2D([], [], color=MID, alpha=0.7, lw=0.7, label=f"Supplier–client link ({len(links)})")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, fontsize=SMALL,
               labelspacing=0.55, handletextpad=0.4, columnspacing=1.0)
    letter(fig, 0.005, 0.99, "a", "India's coal-to-power supply chain")
    fig.text(0.03, 0.115, "Marker size: number of links", fontsize=SMALL, color=TEXT, va="top")

    # ---------------------------------------------------------------- b: the mechanism
    schema(fig.add_axes([0.47, 0.47, 0.525, 0.47]))
    letter(fig, 0.455, 0.99, "b", "Agents and shocks in the model")
    # ---------------------------------------------------------------- c, d: a rail closure
    rail_panels(fig, [0.45, 0.0, 0.2, 0.40], [0.73, 0.09, 0.255, 0.30])
    letter(fig, 0.455, 0.425, "c", "Rail routes of one plant")
    letter(fig, 0.665, 0.425, "d", "A flood closes its lines")
    save(fig, "fig1_overview")


# ============================================================================= fig 2: the reported results in one figure
# one restrained palette: loss components grey / light blue / navy; scenarios grey / blue / red; strategies grey /
# blue / navy. Every value shown is reported in the paper (Supplementary Tables S6-S8 and R28, the tail composition).
SCEN = {"present": GREY, "ssp126": MID, "ssp585": RED}
# protection strategies of panel c: label, colour, dash
ADAPT_LINES = {
    "random": ("Random", GREY, "-"),
    "degree": ("Most links", GREY, (0, (3, 1.5))),
    "exposure": ("Exposure", MID, "-"),
    "exposure_x_value": ("Exposure × value", NAVY, "-"),
    "exposure_x_value_dependence": ("Exp. × (value + dependence)", NAVY, (0, (3, 1.5))),
}
OUTLINE = "#4A4F57"


def _tail_runs(scenario):
    """Paired runs of the 25-yr cell (% of portfolio value)."""
    from analysis import tail

    name, _, iso = data.twins(scenario, PROTECTIONS[25])
    return tail.runs(name, iso)


def _tail_shares(total, supply_chain, worst):
    """Supply-chain share over the worst x% of runs, relative to the share over all runs."""
    order = np.argsort(-total)
    t, s = np.cumsum(total[order]), np.cumsum(supply_chain[order])
    k = np.maximum(1, np.round(len(total) * np.array(worst) / 100).astype(int)) - 1
    share = s[k] / t[k]
    return share / share[0]


def fig2():
    from analysis.tables import table_decomposition

    t, missing = table_decomposition()
    stocks = [main_name("ssp585", p, i) for i in INVENTORY for p in PROTECTIONS]
    if missing or not _have(*stocks) or not paths.TABLES.joinpath("adaptation_strategies.csv").exists():
        print(f"  skipped fig2: missing {missing[:3]}")
        return
    t = t.set_index(["scenario", "protection"])
    fig = plt.figure(figsize=(W, 11.0 * CM))
    # the grid of fig 3 (four columns), each panel spanning two
    left, right, w2 = 0.062, 0.575, 0.405
    top, bottom, h = 0.615, 0.13, 0.30
    worst_dot = dict(marker="o", ls="", ms=2.6, color=OBS, mew=0)  # as the observations in fig 3

    # ---------------------------------------------------------------- a: loss by climate and protection
    ax = fig.add_axes([left, top, w2, h])
    xs = {(s, p): i * (len(PROTECTIONS) + 0.9) + j for i, s in enumerate(SCENARIOS) for j, p in enumerate(PROTECTIONS)}
    for (s, p), x in xs.items():
        r = t.loc[(s, p)]
        bottom_ = 0
        for v, c in [(r.mean_capital, CAPITAL), (r.mean_direct, DOWNTIME), (r.mean_commercial, SUPPLY),
                     (r.mean_rail, MID)]:
            ax.bar(x, v, bottom=bottom_, width=0.75, color=c, lw=0, zorder=2)
            bottom_ += v
        ax.plot([x], [r.tail_total], zorder=3, **worst_dot)
    ax.set_xticks(list(xs.values()), [str(p) for (_, p) in xs], fontsize=5.2)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for s in SCENARIOS:
        mid = np.mean([x for (ss, _), x in xs.items() if ss == s])
        ax.text(mid, -0.11, SHORT[s], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=SMALL,
                color=TEXT)
    ax.set_xlabel("Flood protection (yr) and climate", labelpad=11)
    ax.set_ylim(0, 15)
    ax.set_ylabel("Loss (% of portfolio value)")
    ax.legend(handles=[Patch(color=MID, label="Supply chain: rail"),
                       Patch(color=SUPPLY, label="Supply chain: commercial links"),
                       Patch(color=DOWNTIME, label="Own downtime"), Patch(color=CAPITAL, label="Capital damage"),
                       Line2D([], [], label="Worst 5% of runs (total)", **worst_dot)],
              loc="upper left", fontsize=5.4, handlelength=1.0, labelspacing=0.3)
    _title(ax, "Mean loss by climate and protection")

    # ---------------------------------------------------------------- b: share along the loss distribution
    ax = fig.add_axes([right, top, w2, h])
    worst = [100, 50, 25, 10, 5]  # sets of the worst x% of runs by total loss, each containing the next
    rel, top_band = {}, 0.0
    for s in SCENARIOS:  # share over the worst x% relative to the share over all runs (first dot = 1)
        r = _tail_runs(s)
        rel[s] = _tail_shares(r.total.to_numpy(), r.supply_chain.to_numpy(), worst)
        rng = np.random.default_rng(1)
        boot = np.array([_tail_shares(r.total.to_numpy()[i], r.supply_chain.to_numpy()[i], worst)
                         for i in rng.integers(0, len(r), (500, len(r)))])
        x = np.arange(len(worst))
        hi = np.quantile(boot, 0.95, axis=0)
        top_band = max(top_band, hi.max())
        ax.fill_between(x, np.quantile(boot, 0.05, axis=0), hi, color=SCEN[s], alpha=0.18, lw=0)
        ax.plot(x, rel[s], color=SCEN[s], lw=1.1)
    ends = sorted([[rel[s][-1], s] for s in SCENARIOS])
    for k in range(1, len(ends)):  # keep the end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.006)
    for yv, s in ends:
        ax.text(len(worst) - 0.85, yv, SHORT[s], fontsize=SMALL, color=TEXT, va="center")
    ax.set_ylim(None, max(max(e[0] for e in ends), top_band) + 0.004)
    ax.axhline(1, color=GREY, lw=0.5, ls=(0, (2, 1.5)), zorder=0)
    ax.set_xticks(range(len(worst)), ["All"] + [f"{q}%" for q in worst[1:]])
    ax.set_xlim(-0.3, len(worst) + 0.5)
    ax.set_xlabel("Worst runs by total loss")
    ax.set_ylabel("Relative to all runs")
    ax.legend(handles=[Line2D([], [], color=GREY, lw=1.1, label="Estimate"),
                       Patch(color=GREY, alpha=0.18, label="90% bootstrap interval")],
              loc="upper left", fontsize=5.4, handlelength=1.4, labelspacing=0.3)
    _title(ax, "Supply-chain share in the worst runs (25-yr)")

    # ---------------------------------------------------------------- c: protection strategies | supply-chain information
    # analysis/adaptation.py (10,000 seeds; SSP5-8.5, 25-year protection)
    strat = pd.read_csv(paths.TABLES / "adaptation_strategies.csv").query("scenario == 'ssp585'")
    gain = pd.read_csv(paths.TABLES / "adaptation_supply_chain_gain.csv")
    gap = 0.075
    sub = [fig.add_axes([left, bottom, (w2 - gap) / 2, h]), fig.add_axes([left + (w2 + gap) / 2, bottom, (w2 - gap) / 2, h])]
    ax = sub[0]
    for st, (lab, c, ls) in ADAPT_LINES.items():
        g = strat[strat.strategy == st].sort_values("n")
        ax.fill_between(g.n, g.mean_lo, g.mean_hi, color=c, alpha=0.18, lw=0)
        ax.plot(g.n, g["mean"], color=c, ls=ls, lw=1.1, zorder=3, label=lab)
    ax.set_ylim(0, 14)
    ax.set_xticks([0, 25, 50, 100])
    ax.set_xlim(-4, 104)
    ax.set_xlabel("Flood-exposed assets protected")
    ax.set_ylabel("Mean loss (% of portfolio value)")
    ax.legend(loc="upper right", fontsize=5.0, handlelength=1.8, labelspacing=0.2, borderaxespad=0.2)
    _title(ax, "Mean loss by protection strategy")
    ax = sub[1]
    settings = {"observed": "Observed", "rigid": "Rigid", "hubs": "Hubs", "hubs_rigid": "Hubs\n+ rigid"}
    width, shades = 0.36, {25: "#9AA0A8", 50: "#4A4F57"}
    for k, st in enumerate(settings):
        for j, n in enumerate([25, 50]):
            r = gain[(gain.setting == st) & (gain.n == n)].iloc[0]
            xb = k + (j - 0.5) * width
            ax.bar(xb, r.mean_gain, width=width * 0.88, color=shades[n], lw=0, zorder=2)
            ax.plot([xb, xb], [r.lo, r.hi], color=TEXT, lw=0.5, zorder=2.5)
            ax.plot([xb], [r.tail_cut], zorder=3, **worst_dot)
    ax.axhline(0, color=GREY, lw=0.5, zorder=1)
    ax.set_xticks(range(len(settings)), list(settings.values()), fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-5, 38)
    ax.set_xlabel("Supply chain (hypothetical except observed)")
    ax.set_ylabel("Improvement (%)")
    ax.legend(handles=[Patch(color=shades[25], label="25 assets"), Patch(color=shades[50], label="50 assets"),
                       Line2D([], [], label="Worst 1% of runs", **worst_dot)],
              loc="upper left", fontsize=5.0, handlelength=1.0, labelspacing=0.25)
    _title(ax, "Gain from supply-chain information")

    # ---------------------------------------------------------------- d: plant coal stocks (bars: mean, dots: worst 1%)
    ax = fig.add_axes([right, bottom, w2, h])
    width = 0.26
    shades = ["#D5D8DD", "#9AA0A8", "#4A4F57"]
    for k, p in enumerate(PROTECTIONS):
        for j, i in enumerate(INVENTORY):
            s = data.summary(main_name("ssp585", p, i))
            xb = k + (j - 1) * width
            ax.bar(xb, -s["mean"], width=width * 0.88, color=shades[j], lw=0, zorder=2)
            ax.plot([xb], [-s["es1"]], zorder=3, **worst_dot)
    ax.set_xticks(range(len(PROTECTIONS)), [LEVEL[p] for p in PROTECTIONS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Flood protection (SSP5-8.5)")
    ax.set_ylabel("Loss (% of portfolio value)")
    ax.set_ylim(0, 33)
    ax.legend(handles=[Patch(color=c, label=lab) for c, lab in
                       zip(shades, ["0.2× observed stocks", "Observed stocks", "2× observed stocks"])]
              + [Line2D([], [], label="Worst 1% of runs", **worst_dot)],
              loc="upper right", fontsize=5.4, handlelength=1.0, labelspacing=0.3)
    _title(ax, "Mean loss by plant coal stocks (SSP5-8.5)")

    for ax_, letter_ in zip([fig.axes[i] for i in (0, 1, 2, 4)], "abcd"):  # letters placed as in fig 3
        pos = ax_.get_position()
        fig.text(pos.x0 - 0.055, pos.y1 + 0.05, letter_, fontsize=8, fontweight="bold", color=TEXT, va="top")
    save(fig, "fig2_results")


# ============================================================================= fig 3: calibration and out-of-sample checks
from analysis.calibration import MONTH_DAYS  # noqa: E402


def _monthly(ax, week=False):
    from analysis import calibration
    from analysis.figures import WEEK_MONTHS

    x = WEEK_MONTHS if week else np.arange(1, 13)
    ax.set_xticks(x[::2], [m[0] for m in calibration.MONTHS][::2])
    ax.set_xlim(x[0] - (2 if week else 0.6), x[-1] + (2 if week else 0.6))
    ax.axvspan(x[5] - (2.2 if week else 0.5), x[8] + (2.2 if week else 0.5), color="#F1F3F6", lw=0, zorder=0)


# model: navy where it is fitted to the observations, red where it predicts them out of sample
OBS, OBS_BAR = "#3A3F47", "#D9DCE1"


def _model(check):
    return RED if check else NAVY


def _paths(ax, frame, scale=1.0, check=False):
    weeks = np.arange(len(frame))
    lo, hi = frame.quantile(0.05, axis=1), frame.quantile(0.95, axis=1)
    ax.fill_between(weeks, scale * lo, scale * hi, color=_model(check), alpha=0.18, lw=0)
    ax.plot(weeks, scale * frame.median(axis=1).to_numpy(), color=_model(check), lw=1.1)


def _obs(ax, x, y, lo=None, hi=None):
    if lo is not None:
        ax.vlines(x, lo, hi, color=OBS, lw=0.7, zorder=3)
    ax.scatter(x, y, color=OBS, marker="o", s=9, zorder=4, lw=0)


def _sim_bars(ax, x, b, obs, scale=100, check=False):
    ax.bar(x, scale * obs, width=0.75, color=OBS_BAR, lw=0, zorder=1)
    ax.errorbar(x, scale * b["median"], yerr=[scale * (b["median"] - b["lo"]), scale * (b["hi"] - b["median"])],
                fmt="o", ms=2.4, color=_model(check), elinewidth=0.7, capsize=0, zorder=3)


def _title(a, text):
    a.set_title(text, loc="left", fontsize=FS, fontweight="normal", color=TEXT)


def _monthly_band(a, weekly, check=False):
    """Weekly paths averaged to calendar months: median and 5-95% band."""
    week_month = np.searchsorted(np.cumsum(MONTH_DAYS) / 7, np.arange(len(weekly)) + 0.5, side="right") + 1
    monthly = weekly.groupby(np.minimum(week_month, 12)).mean()
    a.fill_between(monthly.index, monthly.quantile(0.05, axis=1), monthly.quantile(0.95, axis=1), color=_model(check),
                   alpha=0.18, lw=0)
    a.plot(monthly.index, monthly.median(axis=1), color=_model(check), lw=1.1)


def _flood_rate():
    """Daily flood rate by month relative to the annual mean: simulated river floods (25-year blocks)
    against the GloFAS discharge profile they are drawn from (mean over basins, 20 days earlier)."""
    from analysis import calibration
    from prisk import experiment

    profile = experiment.discharge_climatology().iloc[:365]
    profile = (profile / profile.mean()).mean(axis=1).to_numpy()
    observed = pd.Series(profile).groupby(calibration.MONTH_OF_DAY).mean()
    _, floods, years = calibration.simulated_hazards()
    month = calibration.month_of(floods.day)
    block = calibration._blocks(floods.day, years)
    counts = pd.crosstab(month, block).reindex(range(1, 13), fill_value=0)
    rate = counts.div(MONTH_DAYS, axis=0)
    return calibration.band(rate / (counts.sum() / 365)).assign(glofas=observed)


def fig3():
    from analysis import calibration
    from analysis.figures import WEEK_MONTHS

    mc = calibration.mc_paths()["weekly"]
    coal = calibration.mc_paths(overrides=calibration.COAL_CALIBRATION)["weekly"]
    months = calibration.coal_months(calibration.COAL_CALIBRATION)
    obs = calibration.observed_stocks()
    fm, cr, cm, fr = calibration.flood_months(), calibration.cyclone_rates(), calibration.cyclone_months(), _flood_rate()

    fig = plt.figure(figsize=(W, 9.9 * CM))
    cols, w, rows, h = [0.062, 0.290, 0.575, 0.803], 0.177, [0.611, 0.205], 0.263
    ax = [fig.add_axes([c, r, w, h]) for r in rows for c in cols]
    xw = WEEK_MONTHS[obs.index - 1]
    # one header per column: fitted inputs on the left of each pair, the checks they drive on the right
    for i, c in enumerate(cols):
        x0 = c - 0.045
        fig.add_artist(Line2D([x0, c + w], [0.95] * 2, color=RED if i % 2 else NAVY, lw=1.0))
        fig.text(x0, 0.96, "Out-of-sample" if i % 2 else "Fitted", fontsize=FS, fontweight="bold", color=TEXT,
                 va="bottom")
    # a: plant coal burn (input: Ministry of Coal consumption)
    a = ax[0]
    _monthly_band(a, mc["burn"])
    _obs(a, np.arange(1, 13), months["burn"].observed)
    _monthly(a)
    a.set_ylim(0.6, 1.6)
    a.set_ylabel("Relative to the annual mean")
    _title(a, "Plant coal burn")
    # b: mine output (check)
    a = ax[1]
    _monthly_band(a, coal["mines"], check=True)
    _obs(a, np.arange(1, 13), months["mines"].observed)
    _monthly(a)
    a.set_ylim(0.6, 1.6)
    _title(a, "Mine output")
    # c: plant coal stock (fitted)
    a = ax[2]
    _paths(a, mc["stock"])
    _obs(a, xw, obs.fleet, obs.fleet_lo, obs.fleet_hi)
    _monthly(a, week=True)
    a.set_ylim(0, 32)
    a.set_ylabel("Days of coal burn")
    _title(a, "Median plant coal stock")
    # d: plants below 7 days (check)
    a = ax[3]
    _paths(a, mc["below_7"], scale=100, check=True)
    _obs(a, xw, 100 * obs.below_7, 100 * obs.below_7_lo, 100 * obs.below_7_hi)
    _monthly(a, week=True)
    a.set_ylim(0, 62)
    a.set_ylabel("Plants (%)")
    _title(a, "Plants below 7 days of coal")
    # e: flood rate against the discharge profile (fitted, by construction)
    a = ax[4]
    x = np.arange(1, 13)
    a.fill_between(x, fr["lo"], fr["hi"], color=NAVY, alpha=0.18, lw=0)
    a.plot(x, fr["median"], color=NAVY, lw=1.1)
    _obs(a, x, fr.glofas)
    _monthly(a)
    a.set_ylim(0, 3.2)
    a.set_ylabel("Relative to the annual mean")
    _title(a, "Flood rate vs river discharge")
    # f: flood months (check)
    a = ax[5]
    _sim_bars(a, x, fm, fm.emdat, check=True)
    _monthly(a)
    a.set_ylabel("Floods starting (%)")
    _title(a, "Flood season")
    # g: cyclone rates (fitted, by construction)
    a = ax[6]
    xc = np.arange(len(cr))
    _sim_bars(a, xc, cr, cr.ibtracs, scale=1)
    a.set_xticks(xc, ["TD", "TS"] + [str(c) for c in cr.index[2:]])
    a.set_ylabel("Storms per year")
    a.set_xlabel("Saffir-Simpson category")
    _title(a, "Cyclone rate by category")
    # h: cyclone months (check)
    a = ax[7]
    _sim_bars(a, x, cm, cm.ibtracs, check=True)
    _monthly(a)
    a.set_ylabel("Storms, category 1+ (%)")
    _title(a, "Cyclone season")
    key = [Line2D([], [], color=NAVY, lw=1.1, label="Model, fitted: median, 5–95% of runs"),
           Line2D([], [], color=RED, lw=1.1, label="Model, out-of-sample: median, 5–95% of runs"),
           Line2D([], [], marker="o", ls="", color=NAVY, ms=3, label="Model, fitted: median, 5–95% of 25-yr blocks"),
           Line2D([], [], marker="o", ls="", color=RED, ms=3,
                  label="Model, out-of-sample: median, 5–95% of 25-yr blocks"),
           Line2D([], [], marker="o", ls="", color=OBS, ms=3, label="Observed"),
           Patch(color=OBS_BAR, label="Observed share"),
           Patch(color="#F1F3F6", label="Monsoon, June–September")]
    fig.legend(handles=key, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=5.8, ncol=4,
               frameon=False, handlelength=1.6, columnspacing=1.6)
    for i, letter_ in zip((0, 2, 4, 6), "abcd"):  # one letter per pair: fitted input and its check
        pos = ax[i].get_position()
        fig.text(pos.x0 - 0.055, pos.y1 + 0.056, letter_, fontsize=8, fontweight="bold", color=TEXT, va="top")
    save(fig, "fig3_calibration")


numbers = {}


def write_numbers():
    from prisk import paths

    lines = ["% generated by analysis/paper_figures.py"]
    for k, v in numbers.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v:.0f}}}")
    (paths.TABLES / "figure_numbers.tex").write_text("\n".join(lines) + "\n")


FIGURES = {"fig1": fig1, "fig2": fig2, "fig3": fig3}

if __name__ == "__main__":
    setup()
    for n in sys.argv[1:] or FIGURES:
        print(n)
        FIGURES[n]()
    if len(sys.argv) == 1:
        write_numbers()
