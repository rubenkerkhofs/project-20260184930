"""Figures of the paper and the slides.

Every figure is a vector PDF in the house style (analysis/style.py), written to
results/figures/ and copied to slides/figures/. Setup figures (network, hazard,
vulnerability, climate scenarios) need only the input data; result figures need
simulation results and are skipped, with a message, while those are missing.

Country and state outlines: Natural Earth 1:50m (public domain), via cartopy's
download cache.

Usage::

    python -m analysis.figures                 # all figures
    python -m analysis.figures network_map     # one figure
"""

import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analysis import data, style
from analysis.style import (
    ASSET_COLOUR,
    ASSET_LABEL,
    BORDER,
    CM,
    DIRECT_COLOUR,
    GREEN,
    GREY,
    LAND,
    LIGHT,
    MID,
    NAVY,
    PALE,
    PROTECTION_LABEL,
    RED,
    SCENARIO_COLOUR,
    SCENARIO_LABEL,
    STRATEGY_COLOUR,
    STRATEGY_LABEL,
    SUPPLY_CHAIN_COLOUR,
    TEXT,
    WIDTH,
)
from analysis.tables import (
    BEHAVIOUR,
    INVENTORY,
    N_ADAPTED,
    PROTECTIONS,
    REPLACEMENT_FACTORS,
    SCENARIOS,
    SENSITIVITY,
    STRATEGIES,
    adaptation_name,
    main_name,
    table_replacement_value,
)
from prisk import paths

SLIDE_FIGURES = paths.ROOT / "slides" / "figures"
EXTENT = (68.0, 97.5, 7.5, 35.5)  # lon0, lon1, lat0, lat1
COS = np.cos(np.radians(22.0))     # aspect correction of the lon/lat map


def save(fig, name):
    for path in style.save(fig, f"{name}.pdf", paths.FIGURES, SLIDE_FIGURES)[:1]:
        print(f"  {path.relative_to(paths.ROOT)}")


# ============================================================================= map helpers
@lru_cache(maxsize=None)
def outlines():
    import cartopy.io.shapereader as shpreader
    import geopandas as gpd

    countries = gpd.read_file(shpreader.natural_earth("50m", "cultural", "admin_0_countries"))
    states = gpd.read_file(shpreader.natural_earth("50m", "cultural", "admin_1_states_provinces"))
    return countries, states[states.adm0_a3 == "IND"]


def base_map(ax, states=True):
    countries, india_states = outlines()
    lon0, lon1, lat0, lat1 = EXTENT
    near = countries.cx[lon0 - 5:lon1 + 5, lat0 - 5:lat1 + 5]
    near[near.ADM0_A3 != "IND"].plot(ax=ax, color="#F7F8F9", edgecolor=BORDER, linewidth=0.4, zorder=0)
    if states:
        india_states.plot(ax=ax, color=LAND, edgecolor=BORDER, linewidth=0.35, zorder=0)
    else:
        countries[countries.ADM0_A3 == "IND"].plot(ax=ax, color=LAND, edgecolor=BORDER, linewidth=0.4, zorder=0)
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / COS)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_facecolor("white")


# ============================================================================= hazard inputs
@lru_cache(maxsize=None)
def cyclone_exceedance_rate(threshold: float = 25.7) -> pd.Series:
    """Annual rate at which each asset sees cyclone winds above ``threshold`` (m/s),
    present climate: sum over categories of (annual rate) x (share of the category's
    tracks in the event set that exceed the threshold at the asset)."""
    import contextlib
    import io

    import geopandas as gpd

    from prisk import experiment
    from prisk.tropical_cyclone.tc import centroid_key, track_impacts_file

    with contextlib.redirect_stdout(io.StringIO()):
        assets, _, _ = experiment.build_network(experiment.Parameters())
    geo = gpd.GeoDataFrame(assets, geometry=gpd.points_from_xy(assets.longitude, assets.latitude), crs="EPSG:4326")
    with np.load(track_impacts_file(centroid_key(geo))) as npz:
        sids, ptr, idx, wind = npz["sids"], npz["wind_ptr"], npz["wind_idx"], npz["wind"]
    catalogue = pd.read_parquet(paths.TC_CATALOGUE).set_index("sid")
    rates = pd.read_csv(paths.TC_ANNUAL_RATES).set_index("category").annual_rate
    per_track = catalogue.category.map(rates) / catalogue.category.map(catalogue.category.value_counts())
    rate = np.zeros(len(assets))
    for n, sid in enumerate(sids):
        hit = idx[ptr[n]:ptr[n + 1]][wind[ptr[n]:ptr[n + 1]] > threshold]
        rate[np.unique(hit)] += per_track[str(sid)]
    return pd.Series(rate, index=assets.asset_id.values).groupby(level=0).first()


# ============================================================================= setup figures
def network_map():
    """Assets of the coal supply chain and their links."""
    assets = data.assets()
    links = data.supply_chain_links()
    pos = assets.drop_duplicates("asset_id").set_index("asset_id")[["longitude", "latitude"]]
    fig = plt.figure(figsize=(WIDTH, 5.2 * CM))
    ax = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    base_map(ax)
    segments = links.join(pos, on="client").join(pos, on="supplier", rsuffix="_s").dropna()
    for r in segments.itertuples():
        ax.plot([r.longitude, r.longitude_s], [r.latitude, r.latitude_s], color=MID, alpha=0.18, lw=0.3, zorder=1)
    outside = assets[~assets.in_supply_chain]
    ax.scatter(outside.longitude, outside.latitude, s=1.2, color="#B9BEC6", lw=0, zorder=2)
    for kind, marker, size in [("mine", "s", 3.2), ("terminal", "D", 5.0), ("power", "o", 4.0)]:
        sub = assets[assets.in_supply_chain & assets.type.eq(kind)]
        ax.scatter(sub.longitude, sub.latitude, s=size + sub.degree.clip(upper=30) * 0.5, marker=marker,
                   color=ASSET_COLOUR[kind], edgecolor="white", linewidth=0.25, zorder=3)
    # legend and key numbers on the right
    lx = 0.47
    handles = [Line2D([], [], marker=m, ls="", ms=3.2, mfc=ASSET_COLOUR[k], mec="white", mew=0.3,
                      label=ASSET_LABEL[k]) for k, m in [("power", "o"), ("mine", "s"), ("terminal", "D")]]
    handles += [Line2D([], [], marker="o", ls="", ms=2.0, mfc="#B9BEC6", mec="none", label="Not in the supply chain"),
                Line2D([], [], color=MID, alpha=0.5, lw=0.6, label="Supplier-client link")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(lx - 0.01, 0.99), fontsize=5.4, labelspacing=0.75)
    sc = assets[assets.in_supply_chain]
    numbers = [(f"{len(sc)}", f"assets in the supply chain (of {len(assets)})"),
               (f"{(sc.type == 'power').sum()}", "coal power plants"),
               (f"{(sc.type == 'mine').sum()}", "coal mines"),
               (f"{(sc.type == 'terminal').sum()}", "coal terminals"),
               (f"{len(links)}", "supplier-client links")]
    for i, (num, text) in enumerate(numbers):
        y = 0.97 - i * 0.12
        fig.text(lx + 0.27, y - 0.03, num, fontsize=8.5, fontweight="bold", color=NAVY, va="baseline", ha="right")
        fig.text(lx + 0.29, y - 0.03, text, fontsize=5.4, color=TEXT, va="baseline")
    fig.text(lx + 0.29, 0.30, "Marker size: number of supply-chain links", fontsize=4.8, color=GREY)
    save(fig, "network_map")


def hazard_exposure():
    """Present-day flood depth (100-year) and cyclone wind exceedance rate at the assets."""
    assets = data.assets().drop_duplicates("asset_id")
    depths = data.flood_depths()
    present = depths[depths.scenario == "present"].drop_duplicates("asset_id").set_index("asset_id")[100]
    rate = cyclone_exceedance_rate()
    assets = assets.assign(depth=assets.asset_id.map(present).fillna(0),
                           rate=assets.asset_id.map(rate).fillna(0))
    fig, axes = plt.subplots(1, 2, figsize=(9.2 * CM, 5.3 * CM))
    style.margins(fig, left=0.0, right=0.0, top=0.35, bottom=0.0, wspace=0.02)
    from matplotlib.colors import BoundaryNorm, ListedColormap
    blues = ListedColormap(["#C9D3E3", "#9CB0CF", "#6F8DB8", "#3D5F94", NAVY])
    for ax, column, bounds, title, unit in [
        (axes[0], "depth", [0.01, 0.5, 1, 2, 4, 20], "River flood: 100-year depth", "m"),
        (axes[1], "rate", [0.01, 0.02, 0.05, 0.1, 0.2, 1], "Cyclone: rate of winds above 25.7 m/s", "per year"),
    ]:
        base_map(ax)
        zero = assets[assets[column] < bounds[0]]
        hit = assets[assets[column] >= bounds[0]].sort_values(column)
        ax.scatter(zero.longitude, zero.latitude, s=1.4, color="#C4C8CE", lw=0, zorder=2)
        norm = BoundaryNorm(bounds, blues.N)
        points = ax.scatter(hit.longitude, hit.latitude, s=5, c=hit[column], cmap=blues, norm=norm,
                            edgecolor="white", linewidth=0.2, zorder=3)
        ax.set_title(title, loc="left", color=TEXT, fontsize=6.0)
        share = len(hit) / len(assets)
        what = "depth > 0" if column == "depth" else "at least once per 100 years"
        ax.text(0.62, 0.17, f"{len(hit)} of {len(assets)} assets ({share:.0%})\n{what}",
                transform=ax.transAxes, fontsize=4.8, color=GREY, va="bottom")
        cax = ax.inset_axes([0.62, 0.07, 0.34, 0.022])
        bar = fig.colorbar(points, cax=cax, orientation="horizontal", spacing="uniform")
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=4.4, length=1.5, width=0.4, color=GREY)
        bar.set_ticks(bounds[:-1])
        bar.set_ticklabels([f"{b:g}" for b in bounds[:-1]])
        bar.ax.set_title(unit, fontsize=4.6, color=GREY, loc="left", pad=1.5)
    save(fig, "hazard_exposure")



def climate_scenarios():
    """How the hazard changes: flood depths per scenario, cyclone rate multipliers."""
    from prisk.tropical_cyclone.tc import knutson_rate_multipliers

    depths = data.flood_depths()
    exposed = depths.groupby("asset_id")[1000].max() > 0
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.7 * CM), gridspec_kw=dict(width_ratios=[1.25, 1]))
    style.margins(fig, left=0.9, right=0.15, top=0.55, bottom=0.75, wspace=0.3)
    ax = axes[0]
    style.ygrid(ax)
    rps = [5, 10, 25, 50, 100, 200, 500, 1000]
    x = np.arange(len(rps))
    for k, s in enumerate(SCENARIOS):
        sub = depths[(depths.scenario == s) & depths.asset_id.map(exposed)].drop_duplicates("asset_id")
        share = [(sub[rp] > 0).mean() * 100 for rp in rps]
        ax.bar(x + (k - 1) * 0.27, share, width=0.25, color=SCENARIO_COLOUR[s], linewidth=0,
               label=SCENARIO_LABEL[s])
    ax.set_xticks(x, [f"{rp}" for rp in rps])
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel("Flood-exposed assets with water (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", ncol=3, fontsize=5.0, bbox_to_anchor=(0, 1.02), handlelength=0.9, columnspacing=1)
    style.panel(ax, "a", "River floods (GIRI; future = 2051-2100)")
    ax.title.set_position((0, 1.06))

    ax = axes[1]
    style.ygrid(ax)
    groups = [("Categories 0-3", 1), ("Categories 4-5", 4)]
    for k, s in enumerate(["ssp126", "ssp585"]):
        for g, (gname, cat) in enumerate(groups):
            mid = knutson_rate_multipliers(s, 2075, "50")[cat]
            lo = knutson_rate_multipliers(s, 2075, "5/10")[cat]
            hi = knutson_rate_multipliers(s, 2075, "90/95")[cat]
            xx = g + (k - 0.5) * 0.3
            ax.plot([xx, xx], [100 * (lo - 1), 100 * (hi - 1)], color=SCENARIO_COLOUR[s], lw=1.6,
                    solid_capstyle="round", alpha=0.45)
            ax.scatter([xx], [100 * (mid - 1)], color=SCENARIO_COLOUR[s], s=12, zorder=3,
                       edgecolor="white", linewidth=0.4, label=SCENARIO_LABEL[s] if g == 0 else None)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xticks([0, 1], [g for g, _ in groups])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Change in storm frequency, 2075 (%)")
    ax.legend(loc="upper left", fontsize=5.0, handletextpad=0.3)
    ax.text(-0.55, -38, "dot: median\nbar: 5/10th-90/95th pct.", fontsize=4.4, color=GREY, ha="left", va="center")
    style.panel(ax, "b", "Cyclones (Knutson et al. 2020)")
    save(fig, "climate_scenarios")


# ============================================================================= result figures
def _have(*names) -> bool:
    missing = [n for n in names if data.available(n) == 0]
    if missing:
        print(f"  skipped: no results yet for {', '.join(missing)}")
    return not missing


def loss_distribution():
    """Spread of the portfolio loss per protection level and climate scenario."""
    names = [main_name(s, p) for p in PROTECTIONS for s in SCENARIOS]
    if not _have(*names):
        return
    fig, ax = plt.subplots(figsize=(9.2 * CM, 4.4 * CM))
    style.margins(fig, left=2.6, right=0.2, top=0.5, bottom=0.7)
    from matplotlib.transforms import blended_transform_factory
    left = blended_transform_factory(fig.transFigure, ax.transData)
    style.xgrid(ax)
    y, ticks = 0.0, []
    for p in PROTECTIONS:
        for s in SCENARIOS:
            loss = data.portfolio(main_name(s, p)).loss.to_numpy()
            q = np.quantile(loss, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            c = SCENARIO_COLOUR[s]
            ax.plot([q[0], q[6]], [y, y], color=c, lw=0.6, solid_capstyle="butt")
            ax.plot([q[1], q[5]], [y, y], color=c, lw=1.6, alpha=0.55, solid_capstyle="butt")
            ax.plot([q[2], q[4]], [y, y], color=c, lw=3.4, solid_capstyle="butt")
            ax.scatter([loss.mean()], [y], color="white", edgecolor=c, s=10, lw=0.8, zorder=3)
            ax.scatter([data.es(loss, 0.01)], [y], marker="D", color=c, s=7, lw=0, zorder=3)
            ticks.append((y, SCENARIO_LABEL[s]))
            y -= 1
        ax.text(0.0, y + 2, PROTECTION_LABEL[p] + "\nprotection", transform=left,
                ha="left", va="center", fontsize=5.4, fontweight="bold", color=TEXT)
        y -= 0.7
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks], fontsize=5.0)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.yaxis.set_label_position("left")
    ax.yaxis.set_tick_params(labelleft=True)
    for lab in ax.get_yticklabels():
        lab.set_color(TEXT)
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_xlabel("Portfolio loss over 10 years (% of value)")
    ax.yaxis.set_ticks_position("none")
    ax.get_yaxis().set_label_coords(-0.1, 0.5)
    for lab in ax.get_yticklabels():
        lab.set_x(0.0)
    # key
    kx = 0.0
    items = [("25-75%", 3.4, 1.0), ("5-95%", 1.6, 0.55), ("1-99%", 0.6, 1.0)]
    for i, (txt, lw, a) in enumerate(items):
        x0 = kx + 0.02 + i * 0.15
        fig.add_artist(Line2D([x0, x0 + 0.03], [style.fig_y(fig, 0.25)] * 2, color=GREY, lw=lw, alpha=a, transform=fig.transFigure))
        fig.text(x0 + 0.037, style.fig_y(fig, 0.25), txt, fontsize=4.8, color=GREY, va="center")
    fig.add_artist(Line2D([kx + 0.49], [style.fig_y(fig, 0.25)], marker="o", mfc="white", mec=GREY, ms=3, ls="", transform=fig.transFigure))
    fig.text(kx + 0.505, style.fig_y(fig, 0.25), "mean", fontsize=4.8, color=GREY, va="center")
    fig.add_artist(Line2D([kx + 0.62], [style.fig_y(fig, 0.25)], marker="D", color=GREY, ms=2.4, ls="", transform=fig.transFigure))
    fig.text(kx + 0.635, style.fig_y(fig, 0.25), "worst 1% of runs (ES)", fontsize=4.8, color=GREY, va="center")
    save(fig, "loss_distribution")


def tail_composition():
    """Direct vs supply-chain loss along the loss distribution (counterfactual without links)."""
    from analysis import tail

    cases = [(main_name("present", 25), "present_medium_protection_isolated", "Present, medium protection"),
             (main_name("ssp585", 25), "ssp585_medium_protection_isolated", "SSP5-8.5, medium protection"),
             (main_name("ssp585", 100), "ssp585_high_protection_isolated", "SSP5-8.5, high protection")]
    if not _have(*[n for c in cases for n in c[:2]]):
        return
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.6 * CM), sharey=False)
    style.margins(fig, left=0.9, right=0.15, top=0.85, bottom=0.75, wspace=0.28)
    labels = ["0-50", "50-75", "75-90", "90-95", "95-99", "99-100"]
    for k, (ax, (name, iso, title)) in enumerate(zip(axes, cases)):
        q = tail.by_quantile(tail.runs(name, iso))
        direct = q.total - q.supply_chain
        x = np.arange(len(q))
        style.ygrid(ax)
        ax.bar(x, direct, width=0.72, color=DIRECT_COLOUR, linewidth=0)
        ax.bar(x, q.supply_chain, bottom=direct, width=0.72, color=SUPPLY_CHAIN_COLOUR, linewidth=0)
        for xx, total, sh in zip(x, q.total, q.share):
            ax.text(xx, total + 0.02 * q.total.max(), f"{sh:.0%}", ha="center", va="bottom", fontsize=4.4, color=TEXT)
        ax.set_ylim(0, q.total.max() * 1.15)
        ax.set_xticks(x, labels, fontsize=4.6)
        ax.set_xlabel("Percentile of runs by loss")
        style.panel(ax, "abc"[k], title)
    axes[0].set_ylabel("Mean loss (% of value)")
    handles = [Patch(color=DIRECT_COLOUR, label="Direct (loss without links)"),
               Patch(color=SUPPLY_CHAIN_COLOUR, label="Supply chain (with minus without links)")]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02), fontsize=5.0)
    fig.text(0.9 / (WIDTH / CM), style.fig_y(fig, 0.22), "Worst runs on the right. Labels: supply-chain share of the loss.", fontsize=5.0, color=GREY)
    save(fig, "tail_composition")


def adaptation(strategies=None, name="adaptation"):
    """Mean loss and 1% expected shortfall by number of assets adapted, per strategy."""
    strategies = strategies or STRATEGIES
    names = [adaptation_name(s, n) for s in strategies for n in N_ADAPTED]
    have = [n for n in names if data.available(n) > 0]
    if len(have) < len(names):
        print(f"  partial: {len(have)}/{len(names)} adaptation experiments available")
    if not have:
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6 * CM), sharey=True)
    style.margins(fig, left=0.95, right=3.1, top=0.75, bottom=0.75, wspace=0.12)
    ends = {"mean": [], "es1": []}
    for ax, (stat, title) in zip(axes, [("mean", "Mean loss"), ("es1", "Worst 1% of runs (ES)")]):
        style.ygrid(ax)
        for st in strategies:
            pts = [(n, data.summary(adaptation_name(st, n))) for n in N_ADAPTED
                   if data.available(adaptation_name(st, n)) > 0]
            if not pts:
                continue
            xs = [n for n, _ in pts]
            ys = [s[stat] for _, s in pts]
            ax.plot(xs, ys, color=STRATEGY_COLOUR[st], lw=1.2, marker="o", ms=2.6, mec="white", mew=0.3)
            if stat == "mean":
                lo = [s["mean_lo"] for _, s in pts]
                hi = [s["mean_hi"] for _, s in pts]
                ax.fill_between(xs, lo, hi, color=STRATEGY_COLOUR[st], alpha=0.15, lw=0)
            ends[stat].append((ys[-1], st, xs[-1]))
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xticks(N_ADAPTED)
        ax.set_xlabel("Flood-exposed assets adapted")
        style.panel(ax, "ab"[stat == "es1"], title)
    # direct labels at the line ends of panel b, spread apart so they never overlap
    span = np.diff(axes[1].get_ylim())[0]
    placed = []
    for yv, st, xv in sorted(ends["es1"], reverse=True):
        yl = min([yv] + [p - 0.11 * span for p in placed])
        placed.append(yl)
        axes[1].text(xv + 10, yl, STRATEGY_LABEL[st], fontsize=5.0, color=TEXT, va="center", clip_on=False)
        if abs(yl - yv) > 1e-9:
            axes[1].plot([xv + 2, xv + 9], [yv, yl], color=GREY, lw=0.4, clip_on=False)
    axes[0].set_ylabel("Portfolio loss (% of value)")
    fig.text(0.95 / (WIDTH / CM), style.fig_y(fig, 0.22), "SSP5-8.5, low protection. Band: 90% bootstrap interval of the mean.",
             fontsize=5.0, color=GREY)
    save(fig, name)


PAPER_STRATEGIES = ["random", "highest_exposure", "highest_degree"]  # the paper reports these three


def adaptation_paper():
    """Figure of the paper: the three strategies of the paper."""
    adaptation(PAPER_STRATEGIES, "adaptation_paper")


def inventory():
    """Mean loss and ES by inventory level and protection, SSP5-8.5."""
    names = [main_name("ssp585", p, i) for i in INVENTORY for p in PROTECTIONS]
    if not _have(*names):
        return
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.5 * CM))
    style.margins(fig, left=0.9, right=0.15, top=0.85, bottom=0.75, wspace=0.3)
    shades = {5: PALE, 25: MID, 50: NAVY}
    for ax, p in zip(axes, PROTECTIONS):
        style.ygrid(ax)
        for k, i in enumerate(INVENTORY):
            s = data.summary(main_name("ssp585", p, i))
            ax.bar(k, s["mean"], width=0.62, color=shades[i], linewidth=0)
            ax.plot([k, k], [s["mean_lo"], s["mean_hi"]], color=TEXT, lw=0.6)
            ax.scatter([k], [s["es1"]], marker="_", s=60, color=RED, lw=1.0, zorder=3)
        ax.set_xticks(range(len(INVENTORY)), [f"{i} d" for i in INVENTORY])
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xlabel("Inventory target (days of input)")
        style.panel(ax, "abc"[list(PROTECTIONS).index(p)], f"{PROTECTION_LABEL[p]} protection")
    axes[0].set_ylabel("Portfolio loss (% of value)")
    handles = [Patch(color=MID, label="Mean (bar: 90% interval)"),
               Line2D([], [], marker="_", ls="", color=RED, ms=6, mew=1.0, label="Worst 1% of runs (ES)")]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02), fontsize=5.0)
    fig.text(0.9 / (WIDTH / CM), style.fig_y(fig, 0.22), "SSP5-8.5; stocks relative to the observed plant stocks (CEA).", fontsize=5.0, color=GREY)
    save(fig, "inventory")


def sensitivity():
    """Change of the mean loss and ES under each sensitivity variant, grouped by modelling choice."""
    rows = [(g, lab, n, b) for g, lab, n, b in SENSITIVITY if data.available(n) and data.available(b)]
    if not rows:
        print("  skipped: no sensitivity results yet")
        return
    short = {"present": "present", "ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}
    fig, ax = plt.subplots(figsize=(8.8 * CM, 5.4 * CM))
    style.margins(fig, left=3.3, right=0.2, top=0.55, bottom=0.75)
    style.xgrid(ax)
    from matplotlib.transforms import blended_transform_factory
    left = blended_transform_factory(fig.transFigure, ax.transData)
    y, group = 0.0, None
    for g, lab, n, b in rows:
        if g != group:
            y -= 0.35 if group else 0
            ax.text(0.01, y, g, transform=left, ha="left", va="center", fontsize=5.2,
                    fontweight="bold", color=TEXT)
            y -= 1
            group = g
        s, base = data.summary(n), data.summary(b)
        for stat, colour, marker in [("mean", NAVY, "o"), ("es1", RED, "D")]:
            change = 100 * (s[stat] / base[stat] - 1)
            ax.plot([0, change], [y, y], color=LIGHT, lw=0.6, zorder=1)
            ax.scatter([change], [y], color=colour, marker=marker, s=9, zorder=3, edgecolor="white", linewidth=0.3)
        par = data.parameters(n)
        ax.text(0.03, y, lab, transform=left, ha="left", va="center", fontsize=4.8, color=TEXT)
        ax.text(-0.02, y, f"{short[par['climate_scenario']]}, {PROTECTION_LABEL[par['flood_protection']].split()[0].lower()}",
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=4.4, color=GREY)
        y -= 1
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel("Change relative to the main specification (%)")
    handles = [Line2D([], [], marker="o", ls="", color=NAVY, ms=3, label="Mean loss"),
               Line2D([], [], marker="D", ls="", color=RED, ms=3, label="Worst 1% of runs (ES)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.0)
    save(fig, "sensitivity")


def rerouting_mechanics():
    """Output of a plant whose supplier floods, under each rerouting rule (analysis.toy)."""
    from analysis import toy

    runs = toy.all_rules()
    colours = [GREY, RED, MID, NAVY]
    styles = ["-", "-", "--", "-"]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 4.4 * CM))
    style.margins(fig, left=1.0, right=0.15, top=0.35, bottom=0.75)
    style.ygrid(ax)
    days = np.arange(toy.DAYS)
    window = (days >= 10) & (days <= 260)
    ax.axvspan(toy.FLOOD_DAY, toy.FLOOD_DAY + toy.DOWNTIME, color=PALE, lw=0, zorder=0)
    ax.text(toy.FLOOD_DAY + 3, 103.5, "Mine A recovering from a flood", fontsize=4.8, color=GREY, va="bottom")
    for (label, run), colour, ls in zip(runs.items(), colours, styles):
        ax.plot(days[window], run["Plant"].to_numpy()[window], color=colour, ls=ls, lw=1.0)
    ax.set_xlim(10, 260)
    ax.set_ylim(55, 110)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Day")
    ax.set_ylabel("Plant output (% of normal)")
    # direct labels (contracts and the capacity split nearly coincide here)
    style.label(ax, 64, 61.5, "Equal split over own suppliers", va="bottom")
    style.label(ax, 64, 70.5, "Supply contracts, or split by capacity", va="center")
    style.label(ax, 154, 101.5, "Plus a new supplier after 7 days", va="bottom")
    save(fig, "rerouting_mechanics")


def _behaviour(groups, name, height, reference=False):
    rows = [b for b in BEHAVIOUR if b[0] in groups and data.available(b[2]) and data.available(b[3])]
    if reference:  # the base case on top, as the reference row
        rows = [BEHAVIOUR[0]] + rows
    if not rows:
        print(f"  skipped {name}: no results yet")
        return
    stats = {n: data.network_effect(n, iso) for _, _, n, iso, _ in rows}
    main = data.network_effect(main_name("ssp585", 5), BEHAVIOUR[0][3]) \
        if data.available(main_name("ssp585", 5)) and data.available(BEHAVIOUR[0][3]) else None
    fig, ax = plt.subplots(figsize=(WIDTH, height * CM))
    style.margins(fig, left=5.0, right=3.1, top=0.55, bottom=0.75)
    style.xgrid(ax)
    from matplotlib.transforms import blended_transform_factory
    left = blended_transform_factory(fig.transFigure, ax.transData)
    right = blended_transform_factory(ax.transAxes, ax.transData)
    y, group = 0.0, None
    for g, lab, n, _, _ in rows:
        if g != group:
            y -= 0.3 if group else 0
            ax.text(0.008, y, g, transform=left, ha="left", va="center", fontsize=5.0, fontweight="bold", color=TEXT)
            y -= 1
            group = g
        r = stats[n]
        ax.plot([100 * r["share_lo"], 100 * r["share_hi"]], [y, y], color=LIGHT, lw=1.6, solid_capstyle="butt", zorder=1)
        ax.scatter([100 * r["share_tail"]], [y], color=RED, marker="D", s=13, zorder=2, edgecolor="white", linewidth=0.3)
        ax.scatter([100 * r["share"]], [y], color=NAVY, marker="o", s=7, zorder=3, edgecolor="white", linewidth=0.3)
        ax.text(0.02, y, lab, transform=left, ha="left", va="center", fontsize=4.7, color=TEXT)
        ax.text(1.03, y, f"{-r['mean']:.1f}%", transform=right, ha="left", va="center", fontsize=4.6, color=TEXT)
        ax.text(1.17, y, f"{-r['effect']:.2f}", transform=right, ha="left", va="center", fontsize=4.6, color=GREY)
        y -= 1
    top = 0.25
    ax.text(1.03, top + 0.55, "Loss (%)", transform=right, ha="left", va="bottom", fontsize=4.6, color=GREY)
    ax.text(1.17, top + 0.55, "Supply chain (pp)", transform=right, ha="left", va="bottom", fontsize=4.6, color=GREY)
    if main is not None:
        ax.axvline(100 * main["share"], color=GREY, lw=0.5, ls=":", zorder=1)
        ax.text(100 * main["share"] + 0.8, y + 0.55, "base\ncase", fontsize=4.4, color=GREY, ha="left", va="bottom")
    ax.axvline(0, color=GREY, lw=0.5, zorder=1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlim(-4, 60)
    ax.set_xlabel("Supply-chain share of the loss (%): loss with links minus loss without, same hazard events")
    handles = [Line2D([], [], marker="o", ls="", color=NAVY, ms=3, label="All runs (mean)"),
               Line2D([], [], marker="D", ls="", color=RED, ms=3, label="Worst 5% of runs"),
               Line2D([], [], color=LIGHT, lw=1.6, label="90% interval")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=4.8)
    save(fig, name)




def rail_routes():
    """Rail routes of the supply links (OpenStreetMap; scripts/build_rail_network.py)."""
    if not paths.RAIL_ROUTES.exists():
        print("  skipped: rail routes not built")
        return
    routes = pd.read_parquet(paths.RAIL_ROUTES)
    links = routes[routes.linked]
    fig = plt.figure(figsize=(6.4 * CM, 5.4 * CM))
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.93])
    base_map(ax)
    for r in links[links["mode"] == "rail"].itertuples():
        ax.plot(r.lon, r.lat, color=NAVY, alpha=0.12, lw=0.45, zorder=1, solid_capstyle="round")
    local = links[links["mode"] == "local"]
    pos = data.assets().drop_duplicates("asset_id").set_index("asset_id")[["longitude", "latitude"]]
    plants = pos.loc[local.client.unique()]
    ax.scatter(plants.longitude, plants.latitude, s=4, color=RED, edgecolor="white", linewidth=0.25, zorder=3)
    handles = [Line2D([], [], color=NAVY, alpha=0.6, lw=0.8, label=f"Rail route ({(links['mode'] == 'rail').sum()} links)"),
               Line2D([], [], marker="o", ls="", ms=2.6, mfc=RED, mec="white", mew=0.3,
                      label=f"Plant with a local link ({len(local)} links)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=4.8, ncol=1, labelspacing=0.4)
    save(fig, "rail_routes")


def rail_example_map():
    """Local example: the rail routes of one plant and the basin that cuts them."""

    from analysis import rail_example as ex
    from prisk.experiment import _basins

    if not paths.RAIL_ROUTES.exists():
        print("  skipped: rail routes not built")
        return
    basin = ex.chokepoint_basin()
    routes = ex.routes()
    pos = data.assets().drop_duplicates("asset_id").set_index("asset_id")
    mine = routes[(routes.client == ex.PLANT) & routes.linked]
    others = ex.affected_plants(basin).index.difference([ex.PLANT])
    other_routes = routes[routes.client.isin(others) & routes.linked & (routes["mode"] == "rail")]
    crossed = {int(b) for bs in mine.basins for b in bs}
    basins = _basins()
    fig = plt.figure(figsize=(7.0 * CM, 5.6 * CM))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    base_map(ax)
    basins[basins.HYBAS_ID.isin(crossed)].plot(ax=ax, color=PALE, edgecolor="white", linewidth=0.3, zorder=0.5)
    basins[basins.HYBAS_ID == basin].plot(ax=ax, color=RED, alpha=0.35, edgecolor=RED, linewidth=0.5, zorder=0.6)
    for r in other_routes.itertuples():
        ax.plot(r.lon, r.lat, color=GREY, alpha=0.35, lw=0.4, zorder=1)
    for r in mine[mine["mode"] == "rail"].itertuples():
        ax.plot(r.lon, r.lat, color=NAVY, alpha=0.7, lw=0.7, zorder=2)
    sup = pos.loc[mine.supplier]
    ax.scatter(sup.longitude, sup.latitude, s=7, marker="s", color=TEXT, edgecolor="white", linewidth=0.3, zorder=3)
    p = pos.loc[ex.PLANT]
    ax.scatter([p.longitude], [p.latitude], s=26, color=NAVY, edgecolor="white", linewidth=0.5, zorder=4)
    ax.set_xlim(76.5, 88.5)
    ax.set_ylim(12.8, 23.8)
    ax.set_aspect(1 / np.cos(np.radians(18)))
    style.label(ax, p.longitude + 0.35, p.latitude, "Sri Damodaram\nSanjeevaiah (800 MW)", fontsize=4.8, va="center")
    style.label(ax, 82.6, 16.1, "flooded basin\n(Godavari delta)", fontsize=4.8, colour=RED, va="top")
    style.label(ax, 85.4, 21.6, "Talcher and\nIb Valley mines", fontsize=4.8, va="bottom")
    handles = [Line2D([], [], color=NAVY, lw=0.8, label="Its rail routes"),
               Line2D([], [], color=GREY, lw=0.6, alpha=0.6, label="Routes of other plants through the basin"),
               Line2D([], [], marker="s", ls="", ms=2.6, mfc=TEXT, mec="white", label="Its suppliers"),
               Patch(color=PALE, label="Basins its routes cross")]
    ax.legend(handles=handles, loc="upper left", fontsize=4.6, frameon=True, facecolor="white", edgecolor="none",
              framealpha=0.9)
    save(fig, "rail_example_map")


def rail_example_timeline():
    """Output of the example plant when the flood closes the lines, by coal stock and closure length."""
    from analysis import rail_example as ex

    if not paths.RAIL_ROUTES.exists():
        print("  skipped: rail routes not built")
        return
    cases = [("25 days of coal, 10-day closure (base case)", dict(), NAVY, "-"),
             ("25 days of coal, 30-day closure", dict(closure_days=30), MID, "--"),
             ("5 days of coal, 10-day closure", dict(inventory_days=5), RED, "-"),
             ("5 days of coal, 30-day closure", dict(inventory_days=5, closure_days=30), RED, "--"),
             ("... and no rerouting", dict(inventory_days=5, closure_days=30, rerouting=False), GREY, ":")]
    fig, ax = plt.subplots(figsize=(7.2 * CM, 4.6 * CM))
    style.margins(fig, left=1.0, right=0.15, top=0.3, bottom=0.75)
    style.ygrid(ax)
    days = np.arange(ex.DAYS)
    ax.axvspan(ex.FLOOD_DAY, ex.FLOOD_DAY + 10, color=PALE, lw=0, zorder=0)
    ax.axvspan(ex.FLOOD_DAY + 10, ex.FLOOD_DAY + 30, color=PALE, alpha=0.45, lw=0, zorder=0)
    ax.text(ex.FLOOD_DAY + 1, 104, "lines closed", fontsize=4.6, color=GREY, va="bottom")
    for label, kw, colour, ls in cases:
        out = ex.replay(**kw).plant
        ax.plot(days, out.to_numpy(), color=colour, ls="-", lw=0.4, alpha=0.35)  # daily
        ax.plot(days, out.rolling(7, center=True, min_periods=1).mean().to_numpy(), color=colour, ls=ls, lw=1.0,
                label=label)  # 7-day average
    ax.set_xlim(ex.FLOOD_DAY - 10, ex.FLOOD_DAY + 95)
    ax.set_ylim(-5, 112)
    ax.set_xlabel("Day")
    ax.set_ylabel("Plant output (% of normal)")
    ax.legend(loc="lower right", fontsize=4.4, handlelength=2.2, frameon=False)
    save(fig, "rail_example_timeline")




def replacement_value():
    """Supply-chain share if replacement values were a multiple of the benchmark values."""
    t, _ = table_replacement_value()
    if t.empty:
        print("  skipped: no results yet")
        return
    fig, ax = plt.subplots(figsize=(6.6 * CM, 4.0 * CM))
    style.margins(fig, left=1.0, right=1.6, top=0.35, bottom=0.8)
    style.ygrid(ax)
    x = np.array(REPLACEMENT_FACTORS)
    for col, colour, marker, lab in [("share", NAVY, "o", "Supply chain"), ("capital_share", GREY, "s", "Capital damage")]:
        v = 100 * t[col].to_numpy()
        ax.plot(x, v, color=colour, marker=marker, ms=2.6, lw=1.0)
        style.label(ax, x[-1] + 0.06, v[-1], lab)
    ax.axvline(1.0, color=GREY, lw=0.5, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:g}x" for k in x])
    ax.set_xlabel("Replacement value (x benchmark)")
    ax.set_ylabel("Share of the loss (%)")
    ax.set_ylim(0, None)
    save(fig, "replacement_value")


# ============================================================================= methods
def damage_curves():
    """Capital damage: the FEMA (2013) power-plant flood curve (used for all assets), steeper
    published alternatives, and the Emanuel (2011) cyclone curve."""
    from prisk.experiment import _damage_curves

    curves = _damage_curves()
    raw = pd.read_excel(paths.RAW / "damage_curves.xlsx").set_index("depth")
    alt = pd.read_csv(paths.RAW / "vulnerability" / "nirandjan2024_flood_energy.csv").set_index("depth_m")
    depth = curves.index.to_numpy()
    keep = depth <= 3.0
    fig, axes = plt.subplots(1, 2, figsize=(8.6 * CM, 4.4 * CM))
    style.margins(fig, left=0.95, right=0.2, top=0.45, bottom=0.8, wspace=0.42)
    for ax in axes:
        style.ygrid(ax)
    ax = axes[0]
    d = raw.index.to_numpy()
    k = d <= 3.0
    ax.plot(d[k], 100 * raw["huizinga_base"].to_numpy()[k], color=GREY, lw=0.8, ls=(0, (3, 1.5)))
    ka = alt.index <= 3.0
    ax.plot(alt.index[ka], 100 * alt["F6.3"][ka], color=GREY, lw=0.8, ls=(0, (1, 1.2)))
    ax.plot(depth[keep], 100 * curves["damage"].to_numpy()[keep], color=NAVY, lw=1.3)
    style.label(ax, 1.1, 30, "Hazus (FEMA),\npower plants: used", colour=TEXT, fontsize=4.7, va="bottom")
    style.label(ax, 1.65, 52, "Huizinga et al.\n(2017), industry", colour=GREY, fontsize=4.5, va="top")
    style.label(ax, 0.08, 94, "Kok et al. (2005), energy", colour=GREY, fontsize=4.5)
    ax.set(xlim=(0, 3), ylim=(0, 100), xlabel="Depth above protection (m)", ylabel="Damage (% of value)")
    style.panel(ax, "a", "Floods")
    ax = axes[1]
    wind = np.linspace(0, 100, 501)
    v = np.maximum(0, wind - 25.7) / (74.7 - 25.7)
    ax.plot(wind, 100 * v**3 / (1 + v**3), color=NAVY, lw=1.3)
    ax.axvline(25.7, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    ax.axvline(74.7, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    style.label(ax, 27, 88, "threshold\n25.7 m/s", colour=GREY, fontsize=4.4)
    style.label(ax, 76, 30, "half\ndamage\n74.7 m/s", colour=GREY, fontsize=4.4)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Wind at the asset (m/s)")
    style.panel(ax, "b", "Cyclones (Emanuel 2011)")
    save(fig, "damage_curves")


def downtime_curves():
    """Downtime after a flood: Hazus restoration times (COM4: plants and terminals; IND4: mines),
    the plants' functionality threshold, and the submitted curve; cyclone downtime."""
    from prisk.experiment import _damage_curves, hazus_downtime

    depth = np.linspace(0, 4.5, 901)
    com4 = hazus_downtime(depth, "COM4")
    plants = np.where(depth < 1.22, 0, com4)
    ind4 = hazus_downtime(depth, "IND4")
    sub = _damage_curves()["production"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6 * CM, 4.4 * CM), gridspec_kw={"width_ratios": [1.5, 1]})
    style.margins(fig, left=0.95, right=0.2, top=0.45, bottom=0.8, wspace=0.38)
    for ax in axes:
        style.ygrid(ax)
    ax = axes[0]
    ax.plot(sub.index, sub.to_numpy(), color=GREY, lw=0.8, ls=(0, (3, 1.5)))
    ax.plot(depth, ind4, color=TEXT, lw=1.1, drawstyle="steps-post")
    ax.plot(depth, com4, color=RED, lw=1.1, drawstyle="steps-post")
    ax.plot(depth, plants, color=NAVY, lw=1.3, drawstyle="steps-post")
    ax.axvline(1.22, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    style.label(ax, 2.0, 800, "Mines (IND4)", fontsize=4.6, va="bottom")
    style.label(ax, 0.05, 455, "Terminals", fontsize=4.6, va="top")
    style.label(ax, 2.5, 700, "Plants and\nterminals (COM4)", fontsize=4.6, va="top")
    style.label(ax, 1.27, 150, "plants run\nbelow 1.22 m", colour=GREY, fontsize=4.4)
    style.label(ax, 2.6, 380, "submitted", colour=GREY, fontsize=4.4, va="bottom")
    ax.set(xlim=(0, 4.5), ylim=(0, 1000), xlabel="Depth above protection (m)", ylabel="Downtime (days)")
    style.panel(ax, "a", "Floods (Hazus)")
    ax = axes[1]
    wind = np.linspace(0, 100, 501)
    ax.plot(wind, np.where(wind < 25.7, 0, np.ceil(61.96 / (1 + np.exp(-0.1036 * (wind - 69.21))))), color=NAVY,
            lw=1.3)
    ax.set(xlim=(0, 100), ylim=(0, 70), xlabel="Wind at the asset (m/s)")
    style.panel(ax, "b", "Cyclones")
    save(fig, "downtime_curves")


def recovery_profiles():
    """Output after a flood of 1.5 m above protection, by asset type (revised) and as submitted."""
    from prisk.experiment import hazus_downtime
    from prisk.shock.shock import recovery_progress

    days = np.arange(0, 800)
    cases = [("Plant: none until restored", float(hazus_downtime([1.5], "COM4")[0]), 1.0, NAVY, "-"),
             ("Mine: dewatering, ramp", float(hazus_downtime([1.5], "IND4")[0]), 0.5, TEXT, "-"),
             ("Submitted: linear", 365.0, 0.0, GREY, (0, (3, 1.5)))]
    fig, ax = plt.subplots(figsize=(7.6 * CM, 4.2 * CM))
    style.margins(fig, left=1.0, right=0.2, top=0.7, bottom=0.8)
    style.ygrid(ax)
    for lab, rt, delay, colour, ls in cases:
        out = [100 * recovery_progress(t, rt, delay) for t in days]
        ax.plot(days, out, color=colour, lw=1.2, ls=ls, label=lab)
    ax.set(xlim=(0, 800), ylim=(-3, 105), xlabel="Days after the flood", ylabel="Capacity (% of normal)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=4.4, columnspacing=0.9, handlelength=1.3)
    save(fig, "recovery_profiles")


def inventory_mechanics():
    """A plant whose only supplier stops for 40 days, with 5 or 25 days of coal (analysis.toy)."""
    from analysis import toy

    runs = {5: toy.inventory_run(5), 25: toy.inventory_run(25)}
    days = np.arange(toy.DAYS)
    fig, axes = plt.subplots(2, 1, figsize=(7.6 * CM, 5.4 * CM), sharex=True)
    style.margins(fig, left=1.0, right=1.6, top=0.3, bottom=0.8, hspace=0.25)
    for ax in axes:
        style.ygrid(ax)
        ax.axvspan(toy.FLOOD_DAY, toy.FLOOD_DAY + 40, color=PALE, lw=0, zorder=0)
    for stock, colour in [(5, RED), (25, NAVY)]:
        r = runs[stock]
        axes[0].plot(days, r.stock_days, color=colour, lw=1.1)
        axes[1].plot(days, r.output, color=colour, lw=1.1)
        style.label(axes[0], 131, r.stock_days.iloc[125], f"{stock}-day target", fontsize=4.6)
    axes[0].text(toy.FLOOD_DAY + 1, 33, "supplier down", fontsize=4.5, color=GREY, va="top")
    axes[0].set(ylim=(0, 35), ylabel="Coal stock (days)")
    axes[1].set(ylim=(-5, 110), xlim=(10, 130), xlabel="Day", ylabel="Output (%)")
    save(fig, "inventory_mechanics")


def coal_seasonality():
    """Monthly coal consumption and production relative to the annual mean (Ministry of Coal),
    and the monsoon cap on mine output."""
    from prisk import seasonality

    m = seasonality.monthly()
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7.6 * CM, 4.0 * CM))
    style.margins(fig, left=1.0, right=1.9, top=0.3, bottom=0.65)
    style.ygrid(ax)
    ax.axvspan(5.5, 9.5, color=PALE, lw=0, zorder=0)
    ax.plot(x, m.consumption, color=NAVY, lw=1.2, marker="o", ms=2.2)
    ax.plot(x, m.production, color=TEXT, lw=1.2, marker="s", ms=2.2)
    ax.axhline(1, color=GREY, lw=0.5)
    style.label(ax, 12.3, m.consumption.iloc[-1] - 0.04, "Consumption\n= demand d(t)", fontsize=4.6)
    style.label(ax, 12.3, m.production.iloc[-1] + 0.08, "Production\n(monsoon: cap)", fontsize=4.6)
    ax.text(7.5, 1.38, "monsoon", fontsize=4.6, color=GREY, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                       "Dec"]])
    ax.set(xlim=(0.6, 12.4), ylim=(0.7, 1.5), ylabel="Relative to annual mean")
    save(fig, "coal_seasonality")


# ============================================================================= calibration
def _band(ax, x, b, colour=NAVY, label="Model: median, 5-95% of runs"):
    ax.fill_between(x, b["lo"], b["hi"], color=colour, alpha=0.18, lw=0, step=None)
    ax.plot(x, b["median"], color=colour, lw=1.2, marker="o", ms=2.2, label=label)


def _bars_band(ax, x, b, obs, obs_label, sim_label):
    ax.bar(x - 0.2, 100 * obs, width=0.38, color=GREY, label=obs_label)
    ax.bar(x + 0.2, 100 * b["median"], width=0.38, color=NAVY, label=sim_label)
    ax.errorbar(x + 0.2, 100 * b["median"], yerr=[100 * (b["median"] - b["lo"]), 100 * (b["hi"] - b["median"])],
                fmt="none", ecolor=TEXT, elinewidth=0.5, capsize=1.2, capthick=0.5)


def _months(ax):
    from analysis import calibration

    ax.set_xticks(np.arange(1, 13))
    ax.set_xticklabels(calibration.MONTHS, fontsize=4.6)
    ax.set_xlim(0.4, 12.6)


WEEK_MONTHS = (np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) + 15) / 7  # mid-month, in weeks


def _paths(ax, frame, colour=NAVY, scale=1.0, label="Model: one line per simulated year"):
    """Monte Carlo paths (thin) and their median (bold), weekly."""
    weeks = np.arange(len(frame))
    ax.plot(weeks, scale * frame.to_numpy(), color=colour, lw=0.25, alpha=0.06)
    ax.plot(weeks, scale * frame.median(axis=1).to_numpy(), color=colour, lw=1.3, label=label)


def _week_axis(ax):
    from analysis import calibration

    ax.set_xticks(WEEK_MONTHS)
    ax.set_xticklabels(calibration.MONTHS, fontsize=4.6)
    ax.set_xlim(0, 51)


def calib_coal_months():
    """Monte Carlo paths (present hazards) vs Ministry of Coal: plant coal burn and mine output."""
    from analysis import calibration

    mc = calibration.mc_paths(overrides=calibration.COAL_CALIBRATION)["weekly"]
    c = calibration.coal_months(calibration.COAL_CALIBRATION)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.3 * CM), sharey=True)
    style.margins(fig, left=1.0, right=0.2, top=0.45, bottom=0.65, wspace=0.12)
    for ax, key, title in zip(axes, ["burn", "mines"], ["Plants: coal burnt", "Mines: output"]):
        style.ygrid(ax)
        ax.axvspan(WEEK_MONTHS[5] - 2.2, WEEK_MONTHS[8] + 2.2, color=PALE, lw=0, zorder=0)
        _paths(ax, mc[key])
        ax.plot(WEEK_MONTHS, c[key].observed, color=RED, lw=0, marker="D", ms=2.6, label="Ministry of Coal, FY2022-24")
        _week_axis(ax)
        style.panel(ax, "a" if key == "burn" else "b", title)
    axes[0].set(ylim=(0.5, 1.6), ylabel="Relative to the year's mean")
    axes[1].legend(loc="upper center", fontsize=4.8)
    save(fig, "calib_coal_months")


def calib_stocks():
    """Monte Carlo paths of the average plant stock and of the share of plants below 7 days, against the
    observed stocks (CEA daily coal stock reports, July 2024 - October 2026)."""
    from analysis import calibration

    mc = calibration.mc_paths()["weekly"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.3 * CM))
    style.margins(fig, left=1.0, right=0.2, top=0.45, bottom=0.65, wspace=0.3)
    for ax in axes:
        style.ygrid(ax)
        ax.axvspan(WEEK_MONTHS[5] - 2.2, WEEK_MONTHS[8] + 2.2, color=PALE, lw=0, zorder=0)
        _week_axis(ax)
    ax = axes[0]
    _paths(ax, mc["stock"])
    obs = calibration.observed_stocks()
    x = WEEK_MONTHS[obs.index - 1]
    ax.vlines(x, obs.fleet_lo, obs.fleet_hi, color=RED, lw=0.8, zorder=3)
    ax.scatter(x, obs.fleet, color=RED, marker="D", s=10, zorder=4, label="CEA reports: median, range of dates")
    ax.set(ylim=(0, 34), ylabel="Coal stock (days of normal burn)")
    ax.legend(loc="lower left", fontsize=4.6)
    style.panel(ax, "a", "Average stock")
    ax = axes[1]
    _paths(ax, mc["below_7"], scale=100, label=None)
    ax.vlines(x, 100 * obs.below_7_lo, 100 * obs.below_7_hi, color=RED, lw=0.8, zorder=3)
    ax.scatter(x, 100 * obs.below_7, color=RED, marker="D", s=10, zorder=4)
    ax.set(ylabel="Plants below 7 days (%)")
    ax.set_ylim(0, None)
    style.panel(ax, "b", "Plants below 7 days")
    save(fig, "calib_stocks")


def calib_floods():
    """Share of floods starting in each month: simulated (25-year blocks) vs EM-DAT (India)."""
    from analysis import calibration

    f = calibration.flood_months()
    fig, ax = plt.subplots(figsize=(7.6 * CM, 4.3 * CM))
    style.margins(fig, left=1.0, right=0.2, top=0.45, bottom=0.65)
    style.ygrid(ax)
    _bars_band(ax, np.arange(1, 13), f, f.emdat,
               f"EM-DAT, {f.attrs['emdat_events']} floods ({f.attrs['emdat_years'][0]}-{f.attrs['emdat_years'][1]})",
               "Simulated: median, 5-95% of 25-year blocks")
    _months(ax)
    ax.set(ylabel="Floods starting in the month (%)")
    ax.legend(loc="upper left", fontsize=4.5)
    save(fig, "calib_floods")


def calib_flood_states():
    """Share of floods that touch each state: simulated (25-year floods and larger) vs EM-DAT."""
    from analysis import calibration

    f = calibration.flood_states()
    fig, ax = plt.subplots(figsize=(7.6 * CM, 5.6 * CM))
    style.margins(fig, left=2.3, right=0.2, top=0.5, bottom=0.75)
    style.xgrid(ax)
    y = -np.arange(len(f))
    ax.barh(y + 0.2, 100 * f.emdat, height=0.38, color=GREY, label="EM-DAT: share of floods naming the state")
    ax.barh(y - 0.2, 100 * f["median"], height=0.38, color=NAVY, label="Simulated: share of floods (25-yr+)")
    ax.errorbar(100 * f["median"], y - 0.2, xerr=[100 * (f["median"] - f["lo"]), 100 * (f["hi"] - f["median"])],
                fmt="none", ecolor=TEXT, elinewidth=0.5, capsize=1.0, capthick=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(f.index, fontsize=4.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Floods touching the state (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.25, 1.0), ncol=1, fontsize=4.5)
    save(fig, "calib_flood_states")


def calib_cyclones():
    """Storms per year by category and share by month: simulated (25-year blocks) vs IBTrACS."""
    from analysis import calibration

    r, m = calibration.cyclone_rates(), calibration.cyclone_months()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.3 * CM))
    style.margins(fig, left=1.0, right=0.2, top=0.45, bottom=0.65, wspace=0.3)
    ax = axes[0]
    style.ygrid(ax)
    x = np.arange(len(r))
    ax.bar(x - 0.2, r.ibtracs, width=0.38, color=GREY, label="IBTrACS 1980-2025")
    ax.bar(x + 0.2, r["median"], width=0.38, color=NAVY, label="Simulated: median, 5-95% of 25-yr blocks")
    ax.errorbar(x + 0.2, r["median"], yerr=[r["median"] - r["lo"], r["hi"] - r["median"]], fmt="none",
                ecolor=TEXT, elinewidth=0.5, capsize=1.2, capthick=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["TD", "TS"] + [f"Cat {c}" for c in r.index[2:]], fontsize=4.6)
    ax.set(ylabel="Storms per year")
    ax.legend(loc="upper right", fontsize=4.5)
    style.panel(ax, "a", "Annual rate by category")
    ax = axes[1]
    style.ygrid(ax)
    _bars_band(ax, np.arange(1, 13), m, m.ibtracs, "IBTrACS", "Simulated")
    _months(ax)
    ax.set(ylabel="Storms (%)")
    style.panel(ax, "b", "Month, category 1 and above")
    save(fig, "calib_cyclones")


# ============================================================================= maps
def expected_flood_impact(scenario: str = "present", protection: int = 5) -> pd.DataFrame:
    """Per supply-chain asset: expected annual flood damage (% of value) and downtime (days/yr)
    from the GIRI depths, the protection standard, the FEMA damage curve and the Hazus downtime."""
    from prisk.experiment import RETURN_PERIODS, Parameters, asset_kind, flood_curves
    from prisk.utils import return_period_bin_rates

    P = Parameters()
    thresholds = {"power": P.power_functionality_threshold, "mine": P.mine_functionality_threshold,
                  "terminal": P.terminal_functionality_threshold}
    access = {"power": 0.0, "mine": P.mine_access_outage_max_days, "terminal": P.terminal_access_outage_max_days}
    assets = data.assets()
    assets = assets[assets.in_supply_chain].drop_duplicates("asset_id").set_index("asset_id")
    depths = data.flood_depths()
    present = depths[depths.scenario == "present"].drop_duplicates("asset_id").set_index("asset_id")
    future = depths[depths.scenario == scenario].drop_duplicates("asset_id").set_index("asset_id")
    rates = return_period_bin_rates(RETURN_PERIODS)
    rows = {}
    for aid, row in assets.iterrows():
        if aid not in future.index:
            continue
        kind = asset_kind(row["product"])
        curve = flood_curves(1.0, 900, kind, "hazus", thresholds[kind], P.access_outage_upper,
                             P.access_outage_min_days, access[kind])
        prot = present.at[aid, protection] if aid in present.index else 0.0
        damage = downtime = 0.0
        for rp, rate in rates.items():
            above = round(min(max(future.at[aid, rp] - prot, 0.0), curve.index.max()), 2)
            damage += rate * curve.at[above, "damage"]
            downtime += rate * curve.at[above, "production"]
        rows[aid] = (row.latitude, row.longitude, kind, 100 * damage, downtime)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["latitude", "longitude", "kind", "ead", "downtime"])


def flood_impact_map():
    """Expected annual flood damage and downtime of every supply-chain asset (present climate,
    low protection)."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    e = expected_flood_impact()
    fig, axes = plt.subplots(1, 2, figsize=(9.2 * CM, 5.3 * CM))
    style.margins(fig, left=0.0, right=0.0, top=0.35, bottom=0.0, wspace=0.02)
    blues = ListedColormap(["#C9D3E3", "#9CB0CF", "#6F8DB8", "#3D5F94", NAVY])
    for ax, column, bounds, title, unit in [
        (axes[0], "ead", [0.01, 0.1, 0.25, 0.5, 1, 10], "Expected annual flood damage", "% of value"),
        (axes[1], "downtime", [0.5, 5, 10, 20, 40, 400], "Expected annual flood downtime", "days per year"),
    ]:
        base_map(ax)
        zero = e[e[column] < bounds[0]]
        hit = e[e[column] >= bounds[0]].sort_values(column)
        ax.scatter(zero.longitude, zero.latitude, s=1.4, color="#C4C8CE", lw=0, zorder=2)
        norm = BoundaryNorm(bounds, blues.N)
        points = ax.scatter(hit.longitude, hit.latitude, s=5, c=hit[column], cmap=blues, norm=norm,
                            edgecolor="white", linewidth=0.2, zorder=3)
        ax.set_title(title, loc="left", color=TEXT, fontsize=6.0)
        ax.text(0.60, 0.17, f"{len(hit)} of {len(e)} assets\nabove protection",
                transform=ax.transAxes, fontsize=4.8, color=GREY, va="bottom")
        cax = ax.inset_axes([0.62, 0.07, 0.34, 0.022])
        bar = fig.colorbar(points, cax=cax, orientation="horizontal", spacing="uniform")
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=4.4, length=1.5, width=0.4, color=GREY)
        bar.set_ticks(bounds[:-1])
        bar.set_ticklabels([f"{b:g}" for b in bounds[:-1]])
        bar.ax.set_title(unit, fontsize=4.6, color=GREY, loc="left", pad=1.5)
    save(fig, "flood_impact_map")


def flows_map():
    """Modelled coal flows: every supply link, width by annual tonnes (whole-market input weights)."""
    from matplotlib.collections import LineCollection

    from analysis import calibration

    f = calibration.link_flows().sort_values("mt")
    fig, ax = plt.subplots(figsize=(7.0 * CM, 6.4 * CM))
    style.margins(fig, left=0.05, right=0.05, top=0.05, bottom=0.05)
    base_map(ax)
    segs = [[(a, b), (c, d)] for a, b, c, d in zip(f.supplier_lon, f.supplier_lat, f.client_lon, f.client_lat)]
    widths = 0.15 + 2.2 * np.sqrt(f.mt / f.mt.max())
    ax.add_collection(LineCollection(segs, linewidths=widths, colors=NAVY, alpha=0.45, zorder=2))
    plants = f.drop_duplicates("client")
    ax.scatter(plants.client_lon, plants.client_lat, s=2.5, color=NAVY, zorder=3, lw=0)
    sup = f.drop_duplicates("supplier")
    ax.scatter(sup.supplier_lon, sup.supplier_lat, s=2.0, color=TEXT, marker="s", zorder=3, lw=0)
    for mt in (1, 5, 20):
        ax.plot([], [], color=NAVY, alpha=0.6, lw=0.15 + 2.2 * np.sqrt(mt / f.mt.max()), label=f"{mt} Mt/yr")
    ax.legend(loc="lower left", fontsize=4.5, title="Coal flow", title_fontsize=4.5)
    save(fig, "flows_map")


def stocks_map():
    """Median September coal stock of every plant (Monte Carlo, present hazards)."""
    from matplotlib.colors import LinearSegmentedColormap

    from analysis import calibration

    p = calibration.plant_september_stock().sort_values("stock_days", ascending=False)
    cmap = LinearSegmentedColormap.from_list("stock", [RED, "#E8B4AE", PALE, LIGHT, NAVY])
    fig, ax = plt.subplots(figsize=(7.0 * CM, 6.4 * CM))
    style.margins(fig, left=0.05, right=0.05, top=0.05, bottom=0.05)
    base_map(ax)
    sc = ax.scatter(p.longitude, p.latitude, c=p.stock_days.clip(0, 30), cmap=cmap, vmin=0, vmax=30,
                    s=4 + 14 * p.capacity / p.capacity.max(), edgecolor="white", linewidth=0.3, zorder=3)
    cax = fig.add_axes([0.62, 0.13, 0.26, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 10, 20, 30])
    cb.ax.tick_params(labelsize=4.4, length=1.5)
    cb.outline.set_visible(False)
    cax.set_title("September stock (days)", fontsize=4.5, color=GREY, pad=2)
    save(fig, "stocks_map")


def _asset_losses(name: str) -> pd.DataFrame:
    """Mean loss per asset over the runs (% of the asset's value): total and supply chain."""
    from analysis import store

    t = store.update(name)
    g = t.groupby("asset", observed=True)[["replacement_costs", "business_disruption", "upstream_shocks",
                                            "downstream_shocks", "exposure"]].mean()
    g["total"] = 100 * (g.replacement_costs + g.business_disruption) / g.exposure
    g["supply_chain"] = 100 * (g.upstream_shocks + g.downstream_shocks) / g.exposure
    g["direct"] = g.total - g.supply_chain
    loc = data.assets().drop_duplicates("name").set_index("name")[["latitude", "longitude", "type", "asset_id",
                                                                    "degree"]]
    return g.join(loc, how="inner")


def loss_map():
    """Mean loss of every asset (SSP5-8.5, low protection): size = loss, colour = supply-chain part."""
    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped loss_map: no results yet")
        return
    g = _asset_losses(name)
    g = g[g.total > 0.01].sort_values("total")
    share = (g.supply_chain / g.total).clip(0, 1)
    fig, ax = plt.subplots(figsize=(7.0 * CM, 6.4 * CM))
    style.margins(fig, left=0.05, right=0.05, top=0.05, bottom=0.05)
    base_map(ax)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("sc", [LIGHT, NAVY])
    sc = ax.scatter(g.longitude, g.latitude, s=1 + 40 * np.sqrt(g.total / g.total.max()), c=share, cmap=cmap,
                    vmin=0, vmax=1, edgecolor="white", linewidth=0.3, zorder=3)
    cax = fig.add_axes([0.62, 0.13, 0.26, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0%", "50%", "100%"])
    cb.ax.tick_params(labelsize=4.4, length=1.5)
    cb.outline.set_visible(False)
    cax.set_title("Supply-chain share of its loss", fontsize=4.5, color=GREY, pad=2)
    save(fig, "loss_map")


def loss_by_state():
    """Loss by state (SSP5-8.5, low protection): direct and supply chain, % of the state's value."""
    import geopandas as gpd

    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped loss_by_state: no results yet")
        return
    g = _asset_losses(name)
    pts = gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g.longitude, g.latitude), crs="EPSG:4326")
    states = outlines()[1][["name", "geometry"]]
    j = gpd.sjoin(pts, states, how="left", predicate="within")
    j["state"] = j["name"].fillna("Other")
    j["direct_usd"] = (j.total - j.supply_chain) * j.exposure / 100
    j["sc_usd"] = j.supply_chain * j.exposure / 100
    s = j.groupby("state")[["direct_usd", "sc_usd", "exposure"]].sum()
    s["direct"] = 100 * s.direct_usd / s.exposure
    s["sc"] = 100 * s.sc_usd / s.exposure
    s = s[s.exposure > 0].sort_values("direct_usd", ascending=True).tail(14)
    fig, ax = plt.subplots(figsize=(7.0 * CM, 5.6 * CM))
    style.margins(fig, left=2.3, right=0.3, top=0.45, bottom=0.75)
    style.xgrid(ax)
    y = np.arange(len(s))
    ax.barh(y, s.direct, color=DIRECT_COLOUR, height=0.6, label="Direct")
    ax.barh(y, s.sc, left=s.direct, color=SUPPLY_CHAIN_COLOUR, height=0.6, label="Supply chain")
    ax.set_yticks(y)
    ax.set_yticklabels(s.index, fontsize=4.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean loss (% of the state's asset value)")
    ax.legend(loc="lower right", fontsize=4.6)
    save(fig, "loss_by_state")


# ============================================================================= results: decomposition, tail
COMPONENT_COLOUR = {"capital": GREY, "direct": LIGHT, "commercial": NAVY, "rail": RED}
COMPONENT_LABEL = {"capital": "Capital damage", "direct": "Own downtime", "commercial": "Supply chain: commercial",
                   "rail": "Supply chain: rail"}


def loss_decomposition():
    """Loss split by scenario and protection: capital damage, own downtime, supply chain through
    commercial links and through rail closures; all runs and the worst 5% of runs."""
    from analysis.tables import table_decomposition

    t, _ = table_decomposition()
    if t.empty:
        print("  skipped loss_decomposition: no results yet")
        return
    short = {"present": "Present", "ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.0 * CM), sharey=True)
    style.margins(fig, left=2.6, right=0.2, top=0.75, bottom=0.75, wspace=0.08)
    y = -np.arange(len(t))
    for ax, tag, title in zip(axes, ["mean", "tail"], ["All runs (mean)", "Worst 5% of runs"]):
        style.xgrid(ax)
        left = np.zeros(len(t))
        for part in ("capital", "direct", "commercial", "rail"):
            v = t[f"{tag}_{part}"].to_numpy()
            ax.barh(y, v, left=left, color=COMPONENT_COLOUR[part], height=0.62, label=COMPONENT_LABEL[part],
                    edgecolor="white", linewidth=0.4)
            left += v
        ax.set_xlabel("Loss (% of portfolio value)")
        ax.set_title(title, loc="left", fontsize=5.6, color=TEXT)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{short[r.scenario]}, {PROTECTION_LABEL[r.protection].split()[0].lower()}"
                             for r in t.itertuples()], fontsize=4.8)
    axes[0].tick_params(axis="y", length=0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4, fontsize=4.6)
    save(fig, "loss_decomposition")


def _run_asset_losses(name: str) -> pd.DataFrame:
    """Loss (USD, positive) per run and supply-chain asset: total and supply chain."""
    from analysis import store

    t = store.update(name)
    members = set(data.assets().loc[data.assets().in_supply_chain, "name"])
    t = t[t.asset.astype(str).isin(members)]
    return pd.DataFrame({"seed": t.seed.to_numpy(), "asset": t.asset.astype(str).to_numpy(),
                         "loss": (t.replacement_costs + t.business_disruption).to_numpy(),
                         "supply_chain": (t.upstream_shocks + t.downstream_shocks).to_numpy(),
                         "exposure": t.exposure.to_numpy()})


def tail_drivers():
    """Share of the portfolio loss by state: all runs vs the worst 1% of runs."""
    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped tail_drivers: no results yet")
        return
    r = _run_asset_losses(name)
    ids = data.assets().drop_duplicates("name").set_index("name").asset_id
    r["state"] = r.asset.map(ids).map(data.asset_states()).fillna("Other")
    totals = r.groupby("seed").loss.sum()
    worst = set(totals[totals >= totals.quantile(0.99)].index)
    share_all = r.groupby("state").loss.sum() / r.loss.sum()
    w = r[r.seed.isin(worst)]
    share_worst = w.groupby("state").loss.sum() / w.loss.sum()
    sc_worst = w.groupby("state").supply_chain.sum() / w.loss.sum()
    frame = pd.DataFrame({"all": share_all, "worst": share_worst, "sc_worst": sc_worst}).fillna(0)
    frame = frame.sort_values("worst").tail(12)
    fig, ax = plt.subplots(figsize=(7.4 * CM, 5.4 * CM))
    style.margins(fig, left=2.3, right=0.2, top=0.6, bottom=0.75)
    style.xgrid(ax)
    y = np.arange(len(frame))
    ax.barh(y + 0.2, 100 * frame["all"], height=0.38, color=GREY, label="All runs")
    ax.barh(y - 0.2, 100 * frame["worst"], height=0.38, color=NAVY, label="Worst 1% of runs")
    ax.barh(y - 0.2, 100 * frame["sc_worst"], height=0.38, color=RED, label="  of which supply chain")
    ax.set_yticks(y)
    ax.set_yticklabels(frame.index, fontsize=4.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of the portfolio loss (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=3, fontsize=4.5)
    save(fig, "tail_drivers")


def firm_tail():
    """Owners: mean loss and loss in their worst 1% of runs (% of the firm's value), largest owners."""
    from analysis import store

    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped firm_tail: no results yet")
        return
    t = store.update(name, kind="firm")
    t["loss"] = 100 * (t.direct_damages + t.business_disruption) / t.exposure
    t["sc"] = 100 * (t.upstream_shocks + t.downstream_shocks) / t.exposure
    g = t.groupby("firm", observed=True)
    stats = pd.DataFrame({"value": g.exposure.mean(), "mean": g.loss.mean(),
                          "es1": g.loss.apply(lambda x: x[x >= x.quantile(0.99)].mean()),
                          "sc_share": g.sc.mean() / g.loss.mean()})
    stats = stats[stats["mean"] > 0].sort_values("value").tail(30)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("sc", [LIGHT, NAVY])
    fig, ax = plt.subplots(figsize=(7.4 * CM, 5.4 * CM))
    style.margins(fig, left=1.0, right=0.3, top=0.3, bottom=0.75)
    style.ygrid(ax)
    sc = ax.scatter(stats["mean"], stats["es1"], s=6 + 60 * stats.value / stats.value.max(), c=stats.sc_share.clip(0, 1),
                    cmap=cmap, vmin=0, vmax=1, edgecolor="white", linewidth=0.3, zorder=3)
    placed = []
    for firm, r in stats.sort_values("value").tail(8).iterrows():  # the largest owners, without overlaps
        if any(abs(r["es1"] - y) < 0.04 * stats["es1"].max() and abs(r["mean"] - x) < 0.25 * stats["mean"].max()
               for x, y in placed):
            continue
        placed.append((r["mean"], r["es1"]))
        ax.text(r["mean"], r["es1"], "  " + str(firm)[:26], fontsize=4.2, color=TEXT, va="center")
    ax.set(xlabel="Mean loss (% of the firm's value)", ylabel="Worst 1% of runs (%)")
    cax = ax.inset_axes([0.62, 0.1, 0.32, 0.03])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0%", "50%", "100%"])
    cb.ax.tick_params(labelsize=4.2, length=1.5)
    cb.outline.set_visible(False)
    cax.set_title("supply-chain share", fontsize=4.4, color=GREY, pad=2)
    save(fig, "firm_tail")


# ============================================================================= asset-level scatter plots
def exposure_vs_degree():
    """Network degree against expected annual flood damage of every supply-chain asset (data only)."""
    e = expected_flood_impact()
    a = data.assets().drop_duplicates("asset_id").set_index("asset_id")
    e = e.join(a[["degree"]], how="left")
    fig, ax = plt.subplots(figsize=(7.4 * CM, 5.2 * CM))
    style.margins(fig, left=1.0, right=0.3, top=0.55, bottom=0.75)
    style.ygrid(ax)
    for kind in ("mine", "terminal", "power"):
        k = e[e.kind == kind]
        jitter = np.random.default_rng(1).uniform(-0.15, 0.15, len(k))  # degrees are integers
        ax.scatter(k.degree + jitter, k.ead, s=5, color=ASSET_COLOUR[kind], alpha=0.75, lw=0,
                   label=ASSET_LABEL[kind], zorder=3)
    ax.set(xlabel="Supply links (degree)", ylabel="Expected annual flood damage (% of value)")
    ax.set_xlim(0, e.degree.max() + 1)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=4.6)
    save(fig, "exposure_vs_degree")


def asset_losses_scatter():
    """Per asset: direct against supply-chain loss, and supply-chain loss against degree."""
    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped asset_losses_scatter: no results yet")
        return
    g = _asset_losses(name)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.0 * CM))
    style.margins(fig, left=1.0, right=0.3, top=0.45, bottom=0.75, wspace=0.3)
    rng = np.random.default_rng(1)
    for kind in ("mine", "terminal", "power"):
        k = g[g.type == kind]
        axes[0].scatter(k.direct, k.supply_chain, s=5, color=ASSET_COLOUR[kind], alpha=0.75, lw=0,
                        label=ASSET_LABEL[kind])
        axes[1].scatter(k.degree + rng.uniform(-0.15, 0.15, len(k)), k.supply_chain, s=5, color=ASSET_COLOUR[kind],
                        alpha=0.75, lw=0)
    lim = (0, max(g.direct.max(), g.supply_chain.max()) * 1.05)
    axes[0].plot(lim, lim, color=GREY, lw=0.5, ls=":")
    axes[0].set(xlim=lim, ylim=lim, xlabel="Direct loss (% of value)", ylabel="Supply-chain loss (% of value)")
    axes[0].legend(loc="upper left", fontsize=4.6)
    style.panel(axes[0], "a", "Direct vs supply chain")
    axes[1].set(xlabel="Supply links (degree)", ylabel="Supply-chain loss (% of value)")
    axes[1].set_xlim(0, g.degree.max() + 1)
    axes[1].set_ylim(bottom=0)
    style.panel(axes[1], "b", "Supply-chain loss vs network position")
    for ax in axes:
        style.ygrid(ax)
    save(fig, "asset_losses_scatter")


def asset_tail_scatter():
    """Per asset: mean loss against its loss in the portfolio's worst 1% of runs."""
    name = main_name("ssp585", 5)
    if not data.available(name):
        print("  skipped asset_tail_scatter: no results yet")
        return
    r = _run_asset_losses(name)
    totals = r.groupby("seed").loss.sum()
    worst = set(totals[totals >= totals.quantile(0.99)].index)
    value = r.groupby("asset").exposure.mean()
    mean = 100 * r.groupby("asset").loss.mean() / value
    tail = 100 * r[r.seed.isin(worst)].groupby("asset").loss.mean() / value
    kind = data.assets().drop_duplicates("name").set_index("name").type
    fig, ax = plt.subplots(figsize=(7.4 * CM, 5.2 * CM))
    style.margins(fig, left=1.0, right=0.3, top=0.3, bottom=0.75)
    style.ygrid(ax)
    for k in ("mine", "terminal", "power"):
        idx = [a for a in mean.index if kind.get(a) == k]
        ax.scatter(mean.loc[idx], tail.reindex(idx).fillna(0), s=5, color=ASSET_COLOUR[k], alpha=0.75, lw=0,
                   label=ASSET_LABEL[k])
    lim = (0, max(mean.max(), tail.max()) * 1.05)
    ax.plot(lim, lim, color=GREY, lw=0.5, ls=":")
    ax.set(xlim=lim, ylim=lim, xlabel="Mean loss (% of value)", ylabel="Loss in the worst 1% of runs (%)")
    ax.legend(loc="upper left", fontsize=4.6)
    save(fig, "asset_tail_scatter")


# ============================================================================= policy
def adaptation_map(number: int = 100):
    """Assets protected by each strategy (``number`` assets): highest exposure vs highest degree."""
    import contextlib
    import io
    import warnings

    from prisk import experiment

    chosen = {}
    for strategy in ("highest_exposure", "highest_degree"):
        params = experiment.Parameters(adaptation=strategy, number_to_adapt=number, climate_scenario="ssp585")
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assets, _, _, links, exposure = experiment.load_tables(params)
            exposure = experiment.apply_adaptation(exposure.copy(), links, params)
        chosen[strategy] = set(exposure.loc[exposure.flood_protection >= 1e6, "asset_id"])
    a = data.assets()
    a = a[a.in_supply_chain].drop_duplicates("asset_id")
    both = chosen["highest_exposure"] & chosen["highest_degree"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2 * CM, 5.3 * CM))
    style.margins(fig, left=0.0, right=0.0, top=0.35, bottom=0.0, wspace=0.02)
    for ax, (strategy, title) in zip(axes, [("highest_exposure", "Highest exposure first"),
                                            ("highest_degree", "Highest network degree first")]):
        base_map(ax)
        sel = a[a.asset_id.isin(chosen[strategy])]
        rest = a[~a.asset_id.isin(chosen[strategy])]
        ax.scatter(rest.longitude, rest.latitude, s=1.4, color="#C4C8CE", lw=0, zorder=2)
        ax.scatter(sel.longitude, sel.latitude, s=5, color=NAVY if strategy == "highest_degree" else RED,
                   edgecolor="white", linewidth=0.2, zorder=3)
        ax.set_title(title, loc="left", color=TEXT, fontsize=6.0)
        ax.text(0.58, 0.1, f"{number} assets protected\n{len(both)} chosen by both", transform=ax.transAxes,
                fontsize=4.8, color=GREY)
    save(fig, "adaptation_map")


# ============================================================================= robustness
def robustness():
    """Per robustness check (tables.ROBUSTNESS): the conclusions under its variants, with the base case
    as reference (robustness_<key>), and the supply-chain share (robustness_share_<key>, SI)."""
    from analysis import conclusions as cc
    from analysis.tables import ROBUSTNESS

    t, _ = cc.table_conclusions()
    for key, (_, groups) in ROBUSTNESS.items():
        n = sum(1 for b in BEHAVIOUR if b[0] in groups)
        _behaviour(groups, f"robustness_share_{key}", 1.6 + 0.42 * (n + 1 + len(groups)), reference=True)
        if not t.empty:
            rows = t[(t.group.isin(groups)) | (t.experiment == BEHAVIOUR[0][2])]
            if len(rows) > 1:
                _conclusions_matrix(rows, f"robustness_{key}")


def robustness_overview():
    """Range of the supply-chain share and of the loss across the variants of every check."""
    from analysis.tables import ROBUSTNESS

    base_ok = data.available(BEHAVIOUR[0][2]) and data.available(BEHAVIOUR[0][3])
    if not base_ok:
        print("  skipped robustness_overview: no results yet")
        return
    base = data.network_effect(BEHAVIOUR[0][2], BEHAVIOUR[0][3])
    rows = []
    for key, (title, groups) in ROBUSTNESS.items():
        stats = [data.network_effect(n, iso) for g, _, n, iso, _ in BEHAVIOUR
                 if g in groups and data.available(n) and data.available(iso)]
        if stats:
            share = [100 * s["share"] for s in stats]
            loss = [-s["mean"] for s in stats]
            rows.append((title, min(share), max(share), min(loss), max(loss)))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, (1.4 + 0.36 * len(rows)) * CM), sharey=True)
    style.margins(fig, left=3.0, right=0.2, top=0.5, bottom=0.75, wspace=0.08)
    for ax, (lo, hi, ref, xlabel) in zip(axes, [(1, 2, 100 * base["share"], "Supply-chain share of the loss (%)"),
                                                (3, 4, -base["mean"], "Mean loss (% of value)")]):
        style.xgrid(ax)
        for y, r in enumerate(rows):
            ax.plot([r[lo], r[hi]], [-y, -y], color=LIGHT, lw=3.0, solid_capstyle="round")
        ax.axvline(ref, color=NAVY, lw=0.8)
        ax.set_xlabel(xlabel)
    axes[0].set_yticks([-y for y in range(len(rows))])
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=4.8)
    axes[0].spines["left"].set_visible(False)
    axes[1].spines["left"].set_visible(False)
    axes[0].tick_params(axis="y", length=0)
    axes[0].text(100 * base["share"], 0.8, "base case", fontsize=4.5, color=NAVY, ha="center")
    save(fig, "robustness_overview")


def rail_lag():
    """Rail congestion (section 29): coal received relative to coal burnt by rail-fed and pithead plants per
    month (CEA daily coal stock reports), and the seasonal rail lag built from the difference."""
    t = pd.read_csv(paths.PLANT_RAIL_LAG)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.0 * CM))
    style.margins(fig, left=1.0, right=0.2, top=0.5, bottom=0.65, wspace=0.3)
    ax = axes[0]
    style.ygrid(ax)
    x = np.arange(1, 13)
    ax.plot(x, 100 * t.ratio_rail, color=NAVY, lw=1.2, marker="o", ms=2.5, label="Rail-fed plants")
    ax.plot(x, 100 * t.ratio_pithead, color=GREY, lw=1.0, marker="o", ms=2.2, ls="--", label="Pithead plants")
    ax.axhline(100, color=GREY, lw=0.5)
    ax.axvspan(5.5, 9.5, color=PALE, lw=0, zorder=0)
    _months(ax)
    ax.set(ylabel="Received / burnt (%)")
    ax.legend(loc="lower left", fontsize=4.6)
    style.panel(ax, "a", "Coal received, July 2024 - October 2026")
    ax = axes[1]
    style.ygrid(ax)
    from prisk import plant_stocks

    lag = plant_stocks.rail_lag_profile()
    ax.plot(np.arange(365) / 365 * 12 + 0.5, lag, color=RED, lw=1.2)
    ax.axvspan(5.5, 9.5, color=PALE, lw=0, zorder=0)
    _months(ax)
    ax.set(ylabel="Extra transit (days)", ylim=(0, None))
    style.panel(ax, "b", "Seasonal rail lag in the model")
    save(fig, "rail_lag")


def network_robustness(strategies=None, out="network_robustness"):
    """Alternative networks (referee 2.1): (a) supply-chain share on each network of every ensemble;
    (b) loss reduction of the adaptation strategies (100 assets) on each ensemble."""
    from analysis.tables import ISO, NETWORK_STRATEGIES, NETWORKS, network_experiment

    variants = [v for v in NETWORKS if data.available(network_experiment(v)) and data.available(ISO)]
    if not variants:
        print("  skipped network_robustness: no results yet")
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.8 * CM), sharey=True)
    style.margins(fig, left=3.6, right=1.7, top=0.75, bottom=1.35, wspace=0.08)
    ys = {v: -k for k, v in enumerate(variants)}
    ax = axes[0]
    style.xgrid(ax)
    rng = np.random.default_rng(0)
    for v in variants:
        name = network_experiment(v)
        linked, iso = data.portfolio(name), data.portfolio(ISO)
        seeds = linked.index.intersection(iso.index)
        frame = pd.DataFrame({"effect": (linked.loss - iso.loss).loc[seeds], "loss": linked.loss.loc[seeds],
                              "draw": data.network_draw(name).loc[seeds]}).groupby("draw")
        per_net = 100 * frame.effect.mean() / frame.loss.mean()
        if len(per_net) > 1:
            ax.scatter(per_net, ys[v] + rng.uniform(-0.18, 0.18, len(per_net)), s=2.5, color=LIGHT, lw=0, zorder=1)
        r = data.network_effect(name, ISO)
        ax.plot([100 * r["share_lo"], 100 * r["share_hi"]], [ys[v]] * 2, color=NAVY, lw=1.4, zorder=2)
        ax.scatter([100 * r["share"]], [ys[v]], color=NAVY, s=10, zorder=3, edgecolor="white", linewidth=0.3)
        ax.scatter([100 * r["share_tail"]], [ys[v]], color=RED, marker="D", s=10, zorder=3, edgecolor="white",
                   linewidth=0.3)
    ax.set_xlabel("Supply-chain share of the loss (%)")
    ax.set_yticks([ys[v] for v in variants], [NETWORKS[v][0] for v in variants], fontsize=5.0)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    style.panel(ax, "a", "Supply-chain share")
    handles = [Line2D([], [], marker="o", ls="", color=NAVY, ms=3, label="All runs (90% interval)"),
               Line2D([], [], marker="D", ls="", color=RED, ms=3, label="Worst 5%"),
               Line2D([], [], marker="o", ls="", color=LIGHT, ms=2, label="One network")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.3), ncol=3, fontsize=4.6,
              handletextpad=0.2, columnspacing=0.8)

    ax = axes[1]
    style.xgrid(ax)
    strategies = strategies or NETWORK_STRATEGIES[1:]
    offsets = dict(zip(strategies, 0.3 - 0.15 * np.arange(len(strategies)) - 0.075 * (5 - len(strategies))))
    for v in variants:
        names = {st: network_experiment(v, st) for st in NETWORK_STRATEGIES}
        if not all(data.available(n) for n in names.values()):
            continue
        none = data.summary(names["None"])["mean"]
        for st in strategies:
            gain = data.summary(names[st])["mean"] - none  # positive: loss avoided (pp)
            ax.barh(ys[v] + offsets[st], gain, height=0.13, color=STRATEGY_COLOUR[st], lw=0)
        w = data.paired_wins(names["highest_degree"], names["highest_exposure"])
        if w["networks"] > 1:
            ax.text(1.03, ys[v], f"{100 * w['wins_mean']:.0f}% / {100 * w['wins_tail']:.0f}%",
                    transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.6, color=TEXT)
    ax.set_xlabel("Loss avoided by protecting 100 assets (pp of value)")
    style.panel(ax, "b", "Adaptation")
    handles = [Patch(color=STRATEGY_COLOUR[st], label=STRATEGY_LABEL[st]) for st in strategies]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.3), ncol=3, fontsize=4.6,
              handletextpad=0.3, columnspacing=0.8)
    ax.text(1.03, 1.0, "Degree beats\nexposure on\n(mean / worst 10%)\nof networks", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=4.2, color=GREY)
    save(fig, out)


def network_robustness_paper():
    """SI figure: the three strategies of the paper."""
    network_robustness(PAPER_STRATEGIES, "network_robustness_paper")


def conclusions_matrix():
    """Robustness of the key conclusions: the full matrix (SI) and two halves for the slides."""
    from analysis import conclusions as cc

    t, _ = cc.table_conclusions()
    if t.empty:
        print("  skipped conclusions_matrix: no results yet")
        return
    _conclusions_matrix(t, "conclusions_matrix")
    # three parts for the slides, split between groups at about a third of the rows each
    groups = list(dict.fromkeys(t.group))
    sizes = np.cumsum([int((t.group == g).sum()) for g in groups])
    cuts = [0] + [int(np.searchsorted(sizes, len(t) * k / 3)) + 1 for k in (1, 2)] + [len(groups)]
    for part in range(3):
        chosen = groups[cuts[part]:cuts[part + 1]]
        if chosen:
            _conclusions_matrix(t[t.group.isin(chosen)], f"conclusions_matrix_{part + 1}")


def _conclusions_matrix(t, name):
    from analysis import conclusions as cc

    colour = {"holds": NAVY, "inconclusive": PALE, "fails": RED, "n/a": "white"}
    text_colour = {"holds": "white", "inconclusive": TEXT, "fails": "white", "n/a": GREY}
    keys = list(cc.CONCLUSIONS)
    n = len(t)
    line = 0.21  # cm per line of the key below the matrix
    key_height = 0.25 + line * len(keys)
    height = 1.6 + 0.3 * n + key_height
    fig, ax = plt.subplots(figsize=(WIDTH, height * CM))
    style.margins(fig, left=5.6, right=1.4, top=1.3, bottom=0.15 + key_height)
    for k, c in enumerate(keys):  # key: the full statement of every conclusion and what its cell shows
        y_key = (key_height - 0.1 - line * k) / height
        fig.text(0.02, y_key, f"{c} {cc.SHORT[c]}", ha="left", va="top", fontsize=4.3, color=TEXT, fontweight="bold")
        fig.text(0.13, y_key, f"{cc.CONCLUSIONS[c]}.  Cell: {cc.CELL[c]}.", ha="left", va="top", fontsize=4.3,
                 color=TEXT)
    y, group = 0.0, None
    for _, r in t.iterrows():
        if r.group != group:
            y -= 0.35 if group else 0
            ax.text(-0.02, y, r.group, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=4.8,
                    fontweight="bold", color=TEXT)
            y -= 0.85
            group = r.group
        ax.text(-0.02, y, r.variant, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=4.5,
                color=TEXT)
        for k, c in enumerate(keys):
            v = r[f"{c}_verdict"]
            ax.add_patch(plt.Rectangle((k + 0.04, y - 0.42), 0.92, 0.84, color=colour[v], lw=0.4 if v == "n/a" else 0,
                                       ec=LIGHT))
            if v != "n/a":
                label = f"{100 * r[c]:.0f}%" if c == "C1" else (f"{100 * r[c]:+.0f} pp" if c in ("C2", "C3")
                                                               else f"{r[c]:+.1f} pp")
                ax.text(k + 0.5, y, label, ha="center", va="center", fontsize=4.3, color=text_colour[v])
        ax.text(len(keys) + 0.15, y, f"{-r['mean']:.1f}%", ha="left", va="center", fontsize=4.3, color=GREY)
        y -= 1
    for k, c in enumerate(keys):
        ax.text(k + 0.5, 0.75, f"{c}\n{cc.SHORT[c]}", ha="center", va="bottom", fontsize=4.6, color=TEXT,
                fontweight="bold")
    ax.text(len(keys) + 0.15, 0.75, "Mean loss\n(context)", ha="left", va="bottom", fontsize=4.3, color=GREY)
    ax.set_xlim(0, len(keys))
    ax.set_ylim(y + 0.4, 0.6)
    ax.axis("off")
    handles = [Patch(color=colour[v], label=v) for v in ("holds", "inconclusive", "fails")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=4.6, frameon=False)
    save(fig, name)


# ============================================================================= case studies (Hudhud, Fani)
# REVISION_NOTES.md section 42; analysis/case_studies.py
CASE_EXTENT = {"hudhud": (76.0, 91.0, 11.0, 26.5), "fani": (79.0, 92.5, 9.0, 27.5)}
CASE_EXAMPLES = {  # asset hit, port, supply-chain example (not hit)
    "hudhud": ("L100000102068", "T1177", "L100000102432"),
    "fani": ("L100000102665", "T1163", "L100000102159"),
}
WIND_BINS = [(17.5, 25.7, "#F0B9B4", "17.5-25.7 m/s: ports close"), (25.7, 40.0, "#D9665E", "25.7-40 m/s: damage"),
             (40.0, 99.0, "#9E1F18", "above 40 m/s")]
# map labels: (asset ids, label, offset in points)
CASE_LABELS = {
    "hudhud": [(["L100000102068"], "Simhadri plant", (-62, 14)),
               (["L100000102083"], "Vizag Thermal plant", (-70, -4)),
               (["T1177"], "Visakhapatnam port", (14, -22)),
               (["L100000102348", "L100000102338"], "Mahan, Nigrie plants", (-60, 16))],
    "fani": [(["T1163", "T1057"], "Paradip port", (-58, -10)),
             (["T1054"], "Dhamra port", (16, -18)),
             (["L100000102490"], "Randia plant", (-58, 10)),
             (["L100000102665"], "Budge Budge plant", (-66, 12))],
}


def short_name(name: str) -> str:
    for old, new in [(" Super Thermal Power Project", " STPP"), (" Thermal Power Project", " TPP"),
                     (" Thermal Power Station", " TPS"), (" Thermal Power Plant", " TPP"), (" Power Project", " PP"),
                     (" power station", ""), (" Generating Station", ""), (" Port Coal Terminal", " port"),
                     (" Port Dry Bulk Terminal", " port (dry bulk)")]:
        name = name.replace(old, new)
    return name


def _case(case):
    from analysis import case_studies as cs

    if not (cs.OUT / f"{case}_{cs.N_SEEDS}.pkl").exists():
        print(f"  skipped: case study {case} not run (python -m analysis.case_studies)")
        return None
    return cs.replay(case)


def _case_map(case):
    from analysis import case_studies as cs

    r = _case(case)
    if r is None:
        return
    t = r["assets"]
    t = t[t.in_supply_chain.astype(bool)]
    tr = cs.track(case)
    fig, ax = plt.subplots(figsize=(6.6 * CM, 6.4 * CM))
    style.margins(fig, left=0.05, right=0.05, top=0.05, bottom=0.05)
    base_map(ax)
    lon0, lon1, lat0, lat1 = CASE_EXTENT[case]
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    calm = t[~t.hit]
    for kind, marker in [("mine", "s"), ("terminal", "D"), ("power", "o")]:
        sub = calm[calm.type == kind]
        ax.scatter(sub.longitude, sub.latitude, s=3, marker=marker, color="#B9BEC6", lw=0, zorder=2)
    for lo, hi, colour, _ in WIND_BINS:
        for kind, marker in [("mine", "s"), ("terminal", "D"), ("power", "o")]:
            sub = t[(t.wind >= lo) & (t.wind < hi) & (t.type == kind)]
            ax.scatter(sub.longitude, sub.latitude, s=9, marker=marker, color=colour, edgecolor=TEXT, lw=0.25,
                       zorder=4)
    inside = tr[(tr.lon.between(lon0 - 2, lon1 + 2)) & (tr.lat.between(lat0 - 2, lat1 + 2))]
    ax.plot(inside.lon, inside.lat, color=TEXT, lw=0.8, zorder=3)
    daily = inside[inside.time.dt.hour == 0]
    ax.scatter(daily.lon, daily.lat, s=4, color=TEXT, zorder=3)
    for row in daily.itertuples():
        if lon0 < row.lon < lon1 and lat0 < row.lat < lat1:
            ax.text(row.lon + 0.25, row.lat, row.time.strftime("%d %b"), fontsize=4.2, color=GREY, va="center",
                    zorder=5)
    for ids, text, offset in CASE_LABELS[case]:
        rows = t[t.asset_id.isin(ids)]
        if rows.empty:
            continue
        winds = "-".join(dict.fromkeys(f"{w:.0f}" for w in sorted(rows.wind)))
        ax.annotate(f"{text}, {winds} m/s", (rows.longitude.mean(), rows.latitude.mean()), xytext=offset,
                    textcoords="offset points", ha="left", va="center", fontsize=4.4, color=TEXT, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4, shrinkA=0, shrinkB=1.5))
    handles = [Line2D([], [], marker="o", ls="", ms=3, mfc=c, mec="white", mew=0.3, label=l) for _, _, c, l in WIND_BINS]
    handles += [Line2D([], [], marker="o", ls="", ms=2.2, mfc="#B9BEC6", mec="none", label="below 17.5 m/s"),
                Line2D([], [], color=TEXT, lw=0.8, marker="o", ms=1.6, label="observed track (00 UTC)")]
    ax.legend(handles=handles, loc="lower right", fontsize=4.4, title="Model wind at the asset",
              title_fontsize=4.6, frameon=True, framealpha=0.9, edgecolor="none")
    save(fig, f"case_map_{case}")


def _case_mechanics(case):
    from analysis import case_studies as cs

    r = _case(case)
    if r is None:
        return
    t = r["assets"].set_index("asset_id")
    t = t[t.in_supply_chain.astype(bool)]
    example, port, spill = CASE_EXAMPLES[case]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.5 * CM), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    style.margins(fig, left=0.95, right=0.2, top=0.45, bottom=0.8, wspace=0.42)
    wind = np.linspace(0, 80, 400)
    v = np.maximum(0, wind - 25.7) / (74.7 - 25.7)
    damaged = t[t.damage_fraction > 0]
    # a: capital damage
    ax = axes[0]
    style.ygrid(ax)
    ax.plot(wind, 100 * v ** 3 / (1 + v ** 3), color=GREY, lw=0.9)
    ax.scatter(damaged.wind, 100 * damaged.damage_fraction, s=6, color=RED, zorder=3, lw=0)
    offsets = {"hudhud": [(-58, 16), (8, -14)], "fani": [(12, 30), (8, -14)]}[case]
    for aid, offset in zip((example, port), offsets):
        if aid in t.index and t.loc[aid, "damage_fraction"] > 0:
            row = t.loc[aid]
            ax.annotate(f"{short_name(row['name'])}: {100 * row.damage_fraction:.1f}%\n= USD {row.capital / 1e6:.1f} m",
                        (row.wind, 100 * row.damage_fraction), xytext=offset, textcoords="offset points",
                        fontsize=4.4, color=TEXT, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4))
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 45)
    ax.set_xlabel("Wind at the asset (m/s)")
    ax.set_ylabel("Capital damage (% of value)")
    style.panel(ax, "a", "Damage (Emanuel 2011)")
    # b: downtime
    ax = axes[1]
    style.ygrid(ax)
    plant = np.where(wind >= 25.7, np.ceil(61.96 / (1 + np.exp(-0.1036 * (wind - 69.21)))), 0)
    ax.plot(wind, plant, color=NAVY, lw=0.9, label="plants and mines")
    ax.plot(wind, np.where(wind >= 17.5, np.maximum(plant, 4), 0), color=RED, lw=0.9, ls="--", label="ports")
    hit = t[t.downtime > 0]
    for kind, colour in [("power", NAVY), ("mine", TEXT), ("terminal", RED)]:
        sub = hit[hit.type == kind]
        ax.scatter(sub.wind, sub.downtime, s=6, color=colour, zorder=3, lw=0)
    offsets = {"hudhud": [(-75, 20), (10, -10)], "fani": [(-30, 28), (10, -10)]}[case]
    for aid, offset in zip((example, port), offsets):
        if aid in t.index and t.loc[aid, "downtime"] > 0:
            row = t.loc[aid]
            ax.annotate(f"{short_name(row['name'])}: {row.downtime:.0f} days", (row.wind, row.downtime), xytext=offset,
                        textcoords="offset points", fontsize=4.4, color=TEXT,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4))
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 40)
    ax.set_xlabel("Wind at the asset (m/s)")
    ax.set_ylabel("Downtime (days)")
    ax.legend(loc="upper left", fontsize=4.4, frameon=False)
    style.panel(ax, "b", "Downtime")
    # c: output paths, mean over the paired runs
    ax = axes[2]
    style.ygrid(ax)
    days = r["daily"]["storm"].index
    for aid, colour, ls, lab in [(example, NAVY, "-", "hit"), (port, RED, "--", "hit"), (spill, GREY, "-", "supply chain")]:
        if aid not in r["daily"]["storm"]:
            continue
        diff = 100 * (r["daily"]["storm"][aid] - r["daily"]["base"][aid]) + 100
        ax.plot(days, diff.to_numpy(), color=colour, ls=ls, lw=0.9, label=f"{short_name(t.loc[aid, 'name'])} ({lab})")
    ax.axvline(0, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    style.label(ax, -1, 150, "landfall", colour=GREY, fontsize=4.4, ha="right")
    ax.set_xlim(-10, 60)
    ax.set_ylim(0, 165)
    ax.set_yticks([0, 25, 50, 75, 100, 125, 150])
    ax.set_xlabel("Days from landfall")
    ax.set_ylabel("Output (% of the run without storm)")
    ax.legend(loc="upper right", fontsize=4.3, frameon=False)
    style.panel(ax, "c", f"Output, mean of {cs.N_SEEDS} paired runs")
    save(fig, f"case_mechanics_{case}")


def _case_losses(case):
    from analysis import case_studies as cs

    r = _case(case)
    if r is None:
        return
    s = cs.summary(case)
    t = r["assets"]
    t = t[t.in_supply_chain.astype(bool)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.2 * CM), gridspec_kw=dict(width_ratios=[1, 1.6]))
    style.margins(fig, left=2.3, right=0.4, top=0.45, bottom=0.75, wspace=1.15)
    ax = axes[0]
    style.xgrid(ax)
    parts = [("Capital damage", s["capital"], 0, DIRECT_COLOUR), ("Lost output,\nassets hit", s["direct"], 0, MID),
             ("Lost output,\nsupply chain", s["supply_chain"], 1.645 * s["supply_chain_se"], SUPPLY_CHAIN_COLOUR)]
    for k, (lab, val, err, colour) in enumerate(parts):
        ax.barh(k, val, color=colour, height=0.6, xerr=err if err else None, error_kw=dict(lw=0.6, capsize=1.5))
        ax.text(max(val, 0) + 0.02 * max(p[1] for p in parts) + err, k, f"{val:.1f}", va="center", fontsize=4.8,
                color=TEXT)
    ax.set_yticks(range(len(parts)))
    ax.set_yticklabels([p[0] for p in parts], fontsize=5)
    ax.invert_yaxis()
    ax.set_xlim(min(0, s["supply_chain_lo"] * 1.2), max(p[1] for p in parts) * 1.3)
    ax.set_xlabel("USD million (2023-24 prices)")
    style.panel(ax, "a", f"Model loss: {s['total']:.1f} m")
    ax = axes[1]
    style.xgrid(ax)
    sig = t[t.hit | t.significant].sort_values("loss", ascending=False).head(10)
    names = [short_name(n)[:32] for n in sig.name]
    y = np.arange(len(sig))
    ax.barh(y, sig.capital / 1e6, color=DIRECT_COLOUR, height=0.6)
    ax.barh(y, sig.disruption / 1e6, left=sig.capital / 1e6,
            color=[MID if h else SUPPLY_CHAIN_COLOUR for h in sig.hit], height=0.6)
    for k, row in enumerate(sig.itertuples()):
        ax.text(row.loss / 1e6 * 1.12, k,
                f"{row.loss / 1e6:.2f}" if row.loss < 1e7 else f"{row.loss / 1e6:.0f}", va="center", fontsize=4.4,
                color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=4.6)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, sig.loss.max() / 1e6 * 4)
    ax.set_xlabel("USD million (log scale)")
    handles = [Patch(color=DIRECT_COLOUR, label="capital"), Patch(color=MID, label="lost output, hit"),
               Patch(color=SUPPLY_CHAIN_COLOUR, label="lost output, supply chain")]
    ax.legend(handles=handles, loc="lower right", fontsize=4.3, frameon=False)
    style.panel(ax, "b", "Largest losses by asset")
    save(fig, f"case_losses_{case}")


def case_map_hudhud():
    """Hudhud 2014: observed track and model wind at the assets."""
    _case_map("hudhud")


def case_map_fani():
    """Fani 2019: observed track and model wind at the assets."""
    _case_map("fani")


def case_mechanics_hudhud():
    """Hudhud 2014: damage and downtime rules, and output paths of example assets."""
    _case_mechanics("hudhud")


def case_mechanics_fani():
    """Fani 2019: damage and downtime rules, and output paths of example assets."""
    _case_mechanics("fani")


def case_losses_hudhud():
    """Hudhud 2014: the model's loss by component and by asset."""
    _case_losses("hudhud")


def case_losses_fani():
    """Fani 2019: the model's loss by component and by asset."""
    _case_losses("fani")


def ranking_scatter():
    """The two trained rankings (SSP5-8.5): rank by expected own loss against rank by loss avoided
    (spillovers included); the 100 assets each strategy protects."""
    own = paths.protection_ranking("ssp585", "own_loss")
    sys_ = paths.protection_ranking("ssp585", "systemic_loss")
    if not (own.exists() and sys_.exists()):
        print("  skipped: rankings not trained (make rankings)")
        return
    o = pd.read_csv(own).reset_index().rename(columns={"index": "rank_own", "score": "own"})
    s = pd.read_csv(sys_).reset_index().rename(columns={"index": "rank_sys", "score": "systemic"})
    m = o.merge(s, on="asset_id")
    m["rank_own"] += 1
    m["rank_sys"] += 1
    both = (m.rank_own <= 100) & (m.rank_sys <= 100)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.0 * CM))
    style.margins(fig, left=1.0, right=0.3, top=0.45, bottom=0.8, wspace=0.35)
    ax = axes[0]
    for mask, colour, lab in [(both, NAVY, "protected by both"), ((m.rank_own <= 100) & ~both, RED, "own-loss only"),
                              ((m.rank_sys <= 100) & ~both, GREEN, "systemic only"),
                              ((m.rank_own > 100) & (m.rank_sys > 100), "#B9BEC6", "neither")]:
        ax.scatter(m.rank_own[mask], m.rank_sys[mask], s=5, color=colour, lw=0, label=f"{lab} ({int(mask.sum())})")
    ax.axvline(100.5, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    ax.axhline(100.5, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    ax.set_xlabel("Rank by expected own loss (C6)")
    ax.set_ylabel("Rank by loss avoided, spillovers incl. (C7)")
    ax.legend(loc="upper left", fontsize=4.4, frameon=False)
    rho = m[["rank_own", "rank_sys"]].corr(method="spearman").iloc[0, 1]
    style.panel(ax, "a", f"Ranks of the {len(m)} eligible assets (Spearman {rho:.2f})")
    ax = axes[1]
    style.ygrid(ax)
    top = m.sort_values("rank_own").head(40)
    x = np.arange(len(top))
    portfolio = data_portfolio_value()
    ax.bar(x - 0.2, 100 * top.own / portfolio, width=0.4, color=RED,
           label="own loss (isolated network)")
    ax.bar(x + 0.2, top.systemic, width=0.4, color=GREEN, label="loss avoided by protecting it (network)")
    ax.set_xticks(x[::5])
    ax.set_xticklabels([str(i + 1) for i in x[::5]], fontsize=4.6)
    ax.set_xlabel("Asset, by own-loss rank")
    ax.set_ylabel("% of portfolio value")
    ax.legend(loc="upper right", fontsize=4.4, frameon=False)
    style.panel(ax, "b", "Scores of the 40 highest-ranked assets")
    save(fig, "ranking_scatter")


@lru_cache(maxsize=None)
def data_portfolio_value():
    """Value of the supply-chain assets (USD) before any hazard: the denominator of the portfolio loss."""
    import contextlib
    import io
    import warnings

    from prisk import experiment

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, objs, _ = experiment.build_network(experiment.Parameters(climate_scenario="ssp585"))
    members = set(data.assets().loc[lambda a: a.in_supply_chain, "asset_id"])
    return float(sum(o.base_value for aid, o in zip(assets["asset_id"], objs) if aid in members))


def modelling_chain():
    """Figure 2 of the paper: (a) the supply chain and its flood exposure, with the Hudhud track; (b) the
    simulation chain from hazards to the loss distribution; (c) Hudhud 2014 replayed: model wind at the
    assets and model against reported impacts."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    from analysis import case_studies as cs

    r = _case("hudhud")
    base = main_name("ssp585", 25)  # the main text presents medium protection
    if r is None or not _have(base):
        return
    assets = data.assets()
    links = data.supply_chain_links()
    sc = assets[assets.in_supply_chain]
    pos = assets.drop_duplicates("asset_id").set_index("asset_id")[["longitude", "latitude"]]
    depth = data.flood_depths()
    flooded = set(depth[(depth.scenario == "present") & (depth[100] > 0)].asset_id)
    tr = cs.track("hudhud")

    fig = plt.figure(figsize=(WIDTH, 7.6 * CM))

    # ---------------------------------------------------------------- a: network and exposure
    ax = fig.add_axes([0.0, 0.215, 0.35, 0.70])
    base_map(ax)
    segments = links.join(pos, on="client").join(pos, on="supplier", rsuffix="_s").dropna()
    for s in segments.itertuples():
        ax.plot([s.longitude, s.longitude_s], [s.latitude, s.latitude_s], color=MID, alpha=0.18, lw=0.3, zorder=1)
    for kind, marker, size in [("mine", "s", 3.0), ("terminal", "D", 4.5), ("power", "o", 4.0)]:
        sub = sc[sc.type.eq(kind)]
        wet = sub[sub.asset_id.isin(flooded)]
        ax.scatter(wet.longitude, wet.latitude, s=size + 9, marker="o", facecolor="none", edgecolor=RED, lw=0.45,
                   zorder=2)
        ax.scatter(sub.longitude, sub.latitude, s=size, marker=marker, color=ASSET_COLOUR[kind], edgecolor="white",
                   linewidth=0.2, zorder=3)
    ax.plot(tr.lon, tr.lat, color=TEXT, lw=0.7, zorder=4)
    lon0, lon1, lat0, lat1 = CASE_EXTENT_FIG2
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False, ec=GREY, lw=0.5, ls=(0, (2, 1.5)),
                           zorder=5))
    ax.text(lon1 - 0.3, lat1 - 0.4, "c", fontsize=5.6, fontweight="bold", color=GREY, ha="right", va="top")
    handles = [Line2D([], [], marker=m, ls="", ms=2.8, mfc=ASSET_COLOUR[k], mec="white", mew=0.3,
                      label=f"{ASSET_LABEL[k]} ({int((sc.type == k).sum())})")
               for k, m in [("power", "o"), ("mine", "s"), ("terminal", "D")]]
    handles += [Line2D([], [], color=MID, alpha=0.6, lw=0.6, label=f"Supplier-client link ({len(links)})"),
                Line2D([], [], marker="o", ls="", ms=4.0, mfc="none", mec=RED, mew=0.5,
                       label="100-year flood, present climate"),
                Line2D([], [], color=TEXT, lw=0.7, label="Observed cyclone track")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, fontsize=4.4,
               labelspacing=0.5, handletextpad=0.5, columnspacing=0.8)
    fig.text(0.005, 0.965, "a  The coal supply chain and its exposure", fontsize=6.2, fontweight="bold", color=TEXT,
             va="top")

    # ---------------------------------------------------------------- b: simulation chain
    bx = fig.add_axes([0.37, 0.30, 0.29, 0.60])
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    steps = [
        ("Hazards, daily", "River floods (GIRI), coastal floods (Aqueduct),\ncyclones (IBTrACS 1980-2025 event set)"),
        ("Asset impact", "Capital damage (Hazus, Emanuel 2011),\ndowntime (Hazus restoration times)"),
        ("Agent-based supply chain", f"{len(sc)} assets, {len(links)} links: orders, coal stocks,\n"
                                     "rerouting, rail transit"),
        ("Valuation", "Loss in net present value: capital damage,\nown downtime, supply chain"),
    ]
    h, gap = 0.205, 0.058
    for i, (title, text) in enumerate(steps):
        y = 1 - i * (h + gap) - h
        bx.add_patch(FancyBboxPatch((0.02, y), 0.96, h, boxstyle="round,pad=0,rounding_size=0.025",
                                    fc="#EEF1F6", ec="none"))
        bx.add_patch(Rectangle((0.02, y), 0.012, h, fc=NAVY, ec="none"))
        bx.text(0.07, y + h * 0.72, title, fontsize=5.4, fontweight="bold", color=NAVY, va="center")
        bx.text(0.07, y + h * 0.33, text, fontsize=4.4, color=TEXT, va="center", linespacing=1.15)
        if i < len(steps) - 1:
            bx.add_patch(FancyArrowPatch((0.5, y - 0.004), (0.5, y - gap + 0.004), arrowstyle="-|>",
                                         mutation_scale=4, color=GREY, lw=0.6))
    fig.text(0.375, 0.965, "b  Simulation chain", fontsize=6.2, fontweight="bold", color=TEXT, va="top")

    hx = fig.add_axes([0.40, 0.115, 0.25, 0.125])
    loss = -data.portfolio(base).loss
    style.ygrid(hx)
    hx.hist(loss, bins=40, color=LIGHT, lw=0)
    mean, es1 = loss.mean(), loss[loss >= loss.quantile(0.99)].mean()
    for value, colour, text in [(mean, NAVY, f"mean {mean:.1f}%"), (es1, RED, f"worst 1%: {es1:.1f}%")]:
        hx.axvline(value, color=colour, lw=0.7)
        hx.text(value, hx.get_ylim()[1] * 1.02, text, fontsize=4.4, color=colour, ha="center", va="bottom")
    hx.set_yticks([])
    hx.spines["left"].set_visible(False)
    hx.set_xlabel(f"Portfolio loss (% of value): SSP5-8.5, 25-year protection,\n{len(loss):,} Monte Carlo runs",
                  fontsize=4.6, labelpad=1.5)
    hx.tick_params(labelsize=4.6)

    # ---------------------------------------------------------------- c: Hudhud replayed
    t = r["assets"]
    t = t[t.in_supply_chain.astype(bool)]
    cx = fig.add_axes([0.68, 0.40, 0.32, 0.52])
    base_map(cx)
    cx.set_xlim(lon0, lon1)
    cx.set_ylim(lat0, lat1)
    calm = t[~t.hit]
    for kind, marker in [("mine", "s"), ("terminal", "D"), ("power", "o")]:
        sub = calm[calm.type == kind]
        cx.scatter(sub.longitude, sub.latitude, s=2.5, marker=marker, color="#B9BEC6", lw=0, zorder=2)
        for lo, hi, colour, _ in WIND_BINS:
            hit = t[(t.wind >= lo) & (t.wind < hi) & (t.type == kind)]
            cx.scatter(hit.longitude, hit.latitude, s=8, marker=marker, color=colour, edgecolor=TEXT, lw=0.25,
                       zorder=4)
    inside = tr[tr.lon.between(lon0 - 2, lon1 + 2) & tr.lat.between(lat0 - 2, lat1 + 2)]
    cx.plot(inside.lon, inside.lat, color=TEXT, lw=0.7, zorder=3)
    for ids, text, offset in [(["L100000102068"], "Simhadri", (-30, 12)), (["T1177"], "Visakhapatnam port", (-58, -14))]:
        rows = t[t.asset_id.isin(ids)]
        cx.annotate(text, (rows.longitude.mean(), rows.latitude.mean()), xytext=offset, textcoords="offset points",
                    fontsize=4.4, color=TEXT, va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4, shrinkA=0, shrinkB=1.5))
    handles = [Line2D([], [], marker="o", ls="", ms=2.6, mfc=c, mec="white", mew=0.3, label=lab.split(":")[0])
               for _, _, c, lab in WIND_BINS]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.68, 0.30), ncol=3, fontsize=4.2,
               title="Model wind at the asset", title_fontsize=4.4, handletextpad=0.2, columnspacing=0.6,
               alignment="left")
    fig.text(0.685, 0.965, "c  Hudhud (2014) replayed", fontsize=6.2, fontweight="bold", color=TEXT, va="top")

    comp = cs.comparison("hudhud").set_index("item")
    rows = [("Simhadri: shutdown", "Simhadri shutdown", "days", 0), ("Simhadri: generation lost",
             "Simhadri output lost", "GWh", 0), ("Simhadri: repair cost", "Simhadri repairs", "USD m", 1),
            ("Visakhapatnam port: closed", "Port closure", "days", 0)]
    y0 = 0.235
    fig.text(0.88, y0, "Reported", fontsize=4.6, color=GREY, ha="right", fontweight="bold")
    fig.text(0.97, y0, "Model", fontsize=4.6, color=NAVY, ha="right", fontweight="bold")
    for k, (item, text, unit, digits) in enumerate(rows):
        y = y0 - 0.045 * (k + 1)
        fig.text(0.685, y, f"{text} ({unit})", fontsize=4.6, color=TEXT)
        fig.text(0.88, y, f"{comp.loc[item, 'reported']:.{digits}f}", fontsize=4.6, color=GREY, ha="right")
        fig.text(0.97, y, f"{comp.loc[item, 'model']:.{digits}f}", fontsize=4.6, color=NAVY, ha="right")
    fig.text(0.685, y0 - 0.045 * 5.2, f"Model: mean of {cs.N_SEEDS} paired runs; Simhadri 500 MW in the network",
             fontsize=4.0, color=GREY)
    save(fig, "modelling_chain")


CASE_EXTENT_FIG2 = (78.0, 88.5, 14.0, 24.5)  # panel c of modelling_chain (Hudhud landfall region)


FIGURES = {f.__name__: f for f in [
    # paper
    modelling_chain, adaptation_paper, network_robustness_paper,
    # case and data
    network_map, hazard_exposure, climate_scenarios, coal_seasonality, rail_routes,
    # methods
    damage_curves, downtime_curves, flood_impact_map, recovery_profiles, inventory_mechanics, rerouting_mechanics,
    rail_example_map, rail_example_timeline, rail_lag,
    flows_map,
    # calibration
    calib_coal_months, calib_stocks, stocks_map, calib_floods, calib_cyclones,
    exposure_vs_degree, adaptation_map,
    case_map_hudhud, case_mechanics_hudhud, case_losses_hudhud, case_map_fani, case_mechanics_fani, case_losses_fani,
    # results
    loss_distribution, loss_decomposition, tail_composition, tail_drivers, firm_tail, loss_map, loss_by_state,
    asset_losses_scatter, asset_tail_scatter, adaptation, ranking_scatter, inventory, replacement_value,
    # robustness
    robustness_overview, robustness, sensitivity, network_robustness, conclusions_matrix,
]}


def main(names=None) -> None:
    style.setup()
    for name in names or FIGURES:
        print(name)
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:] or None)
