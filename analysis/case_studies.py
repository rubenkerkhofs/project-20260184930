"""Case studies: the observed tracks of Cyclone Hudhud (2014) and Cyclone Fani (2019) replayed through the
base model (REVISION_NOTES.md section 42).

Each storm is one event in the present-climate base case (low protection, observed coal stocks): the
model's ER11 wind field of the IBTrACS track gives the wind at every asset; the asset's damage and
downtime follow from the wind (Emanuel 2011 damage, the downtime curve, ports closed at least 4 days from
17.5 m/s); rail routes through the basins the storm enters close for 3 days. Nothing else happens: no
floods (also not the rain the storm brings), no other cyclones, no storm surge. Every run is paired with
a run without the storm on the same seed (same demand noise), so the difference is the storm's loss:

* capital damage (USD): damage fraction x replacement value;
* lost output (USD): days of normal output not produced x contribution margin, at the asset hit
  (direct) and at assets that lose inputs or clients (supply chain), net of the output that other
  suppliers gain.

Reported damages (sources in REPORTED) are compared in their own units: repair costs (INR crore,
converted at the year's rate) and lost generation (million units, MU = GWh).

Usage::

    python -m analysis.case_studies          # writes results/case_studies/ and results/tables/case_studies.tex
"""

import contextlib
import io
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from prisk import paths

OUT = paths.RESULTS / "case_studies"
N_SEEDS = 200  # paired runs; the storm shifts the shared random stream (transport times, demand noise),
#                so assets far from the storm differ by chance: per-asset results are means with standard errors
YEARS = 2  # the storm in year 1; year 2 holds the recovery
WINDOW = (30, 150)  # days before and after landfall kept for the daily output paths
BASE = dict(climate_scenario="present", flood_protection=5, time_horizon=YEARS)

# storm -> IBTrACS sid, landfall day of the year (0 = 1 January), landfall date, Saffir-Simpson category at landfall
# (IBTrACS: about 100 kt), rupees per dollar that year
CASES = {
    "hudhud": dict(storm="Hudhud", year=2014, sid="2014279N11096", landfall_day=284, date="12 October 2014",
                   category=3, inr_per_usd=61.0, region="Andhra Pradesh (Visakhapatnam)"),
    "fani": dict(storm="Fani", year=2019, sid="2019116N02090", landfall_day=122, date="3 May 2019",
                 category=3, inr_per_usd=70.0, region="Odisha (Puri)"),
}

# Reported damages and outages of coal and coal-power assets (and of the regional power sector, for context)
REPORTED = {
    "hudhud": [
        dict(item="Simhadri: repair cost", asset="L100000102068",
             kind="capital", inr_crore=34.0, source="Lok Sabha, unstarred question 3148, 11 December 2014"),
        dict(item="Simhadri: generation lost", asset="L100000102068", kind="generation_mu",
             value=373.0, source="Lok Sabha, unstarred question 3148, 11 December 2014"),
        dict(item="Simhadri: shutdown", asset="L100000102068", kind="days", value=4.0,
             source="Lok Sabha (2014); restart after 4 days, full output limited by the grid"),
        dict(item="Visakhapatnam port: loss", asset="port:Visakhapatnam", kind="capital_and_loss",
             inr_crore=232.0, source="Port chairman M.T. Krishna Babu, PTI, 30 October 2014"),
        dict(item="Visakhapatnam port: closed", asset="port:Visakhapatnam", kind="days",
             value=5.0, source="PTI / Deccan Chronicle, October 2014 (5 days to almost a week)"),
    ],
    "fani": [
        dict(item="Power sector damage (grid only)", asset="region",
             kind="capital_td", inr_crore=8138.7,
             source="Govt. of Odisha, World Bank, ADB, UN: Cyclone Fani DLNA (2019), Table 6.3"),
        dict(item="Power sector revenue lost (grid)", asset="region",
             kind="loss_td", inr_crore=253.5, source="Cyclone Fani DLNA (2019), section 6.3.1"),
        dict(item="Damage at plants and coal assets", asset="region", kind="capital", inr_crore=0.0,
             source="Cyclone Fani DLNA (2019): no damage to generation reported"),
        dict(item="Paradip port: closed", asset="port:Paradip", kind="days", value=2.0,
             source="Maritime Gateway (2019): Paradip Port after Fani"),
    ],
}


def _name_ids():
    from analysis import data
    a = data.assets()
    return a.drop_duplicates("name").set_index("name").asset_id


@lru_cache(maxsize=None)
def winds(case: str) -> pd.Series:
    """Model wind (m/s) at every asset for the storm's observed track (asset_id -> wind)."""
    from analysis.calibration import _assets_gdf
    from prisk.tropical_cyclone import TropicalCycloneSim

    g = _assets_gdf().reset_index(drop=True)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = TropicalCycloneSim(assets=g, asset_objects=[], random_seed=1)
        _, cid, wind = sim._track_impact(CASES[case]["sid"])
    w = pd.Series(0.0, index=g["asset_id"].to_numpy())
    w.iloc[np.asarray(cid, dtype=int)] = np.asarray(wind, dtype=float)
    return w.groupby(level=0).max()


@lru_cache(maxsize=None)
def track(case: str) -> pd.DataFrame:
    """Observed track (lon, lat, days since the first point, time, wind in knots)."""
    import pickle

    from prisk.flood.tc_coupling import track_points

    with open(paths.require(paths.tc_track_file(CASES[case]["sid"])), "rb") as f:
        t = pickle.load(f)
    points = track_points(t)
    points["wind_kn"] = np.asarray(t.max_sustained_wind.values, dtype=float)
    return points


def _run(task) -> dict:
    """One seed: the network with and without the storm; per asset, the storm's loss and output path."""
    case, seed, keep_daily = task
    from prisk import experiment
    from prisk.kernel import Kernel
    from prisk.kernel.message import TropicalCycloneEvent

    c = CASES[case]
    t = track(case)
    w = winds(case)
    out = {}
    for label in ("base", "storm"):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = experiment.Parameters(seed=int(seed), hazards=False, **BASE)
            assets, objs, _ = experiment.build_network(p)
            np.random.seed(p.seed)
            kernel = Kernel(assets=objs, insurers=[])
            ids = assets["asset_id"].to_numpy()
            if label == "storm":
                for obj, aid in zip(objs, ids):
                    v = float(w.get(aid, 0.0))
                    if v > 17.5:
                        TropicalCycloneEvent(time=c["landfall_day"], wind_speed=v, asset=obj).send(kernel)
                if p.rail_cyclone_closures and c["category"] >= p.rail_cyclone_category:
                    start = c["landfall_day"] - int(np.floor(_landfall_offset(t)))
                    entries = experiment.flood_model(p.tc_coupling).cyclone_entries([start], [t])
                    experiment.set_rail_closures(assets, objs, pd.DataFrame(columns=["basin", "return_period", "day"]),
                                                 p, entries)
            else:
                experiment.set_rail_closures(assets, objs, pd.DataFrame(columns=["basin", "return_period", "day"]),
                                             p, None)
            kernel.run(time_horizon=int(YEARS * 365), seed=p.seed)
        out[label] = {
            "capital": np.array([o.total_replacement_costs for o in objs]),
            "disruption": np.array([o.total_business_disruption for o in objs]),
            "direct": np.array([o.direct_disruptions.sum() for o in objs]),
            "upstream": np.array([o.upstream_shocks.sum() for o in objs]),
            "downstream": np.array([o.downstream_shocks.sum() for o in objs]),
            "output": np.array([np.asarray(o.production_history, dtype=float) for o in objs]),
            "normal": np.array([max(o.capacity.current, 1e-12) for o in objs]),
            "margin": np.array([o.daily_margin_per_unit for o in objs]),
            "ids": ids,
        }
    b, s = out["base"], out["storm"]
    lost_days = (b["output"] - s["output"]).sum(1) / b["normal"]
    frame = pd.DataFrame({
        "asset_id": b["ids"], "seed": int(seed),
        "capital": s["capital"] - b["capital"],
        "disruption": s["disruption"] - b["disruption"],
        "direct": s["direct"] - b["direct"],
        "upstream": s["upstream"] - b["upstream"],
        "downstream": s["downstream"] - b["downstream"],
        "lost_days": lost_days,
    })
    window = slice(c["landfall_day"] - WINDOW[0], c["landfall_day"] + WINDOW[1])
    daily = {k: (out[k]["output"][:, window] / b["normal"][:, None]).astype(np.float32) for k in ("base", "storm")}
    return {"frame": frame, "daily": daily}


def _landfall_offset(t: pd.DataFrame) -> float:
    """Days from the first track point to landfall (the point closest to the landfall date)."""
    return float(t.offset_days.iloc[int(np.argmax(t.wind_kn.fillna(0).to_numpy()))])


@lru_cache(maxsize=None)
def replay(case: str, n_seeds: int = N_SEEDS, workers: int = 20) -> dict:
    """Mean loss per asset over ``n_seeds`` paired runs, and the daily output paths of seed 1.
    Cached in results/case_studies/."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{case}_{n_seeds}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    tasks = [(case, s, False) for s in range(1, n_seeds + 1)]
    with ProcessPoolExecutor(min(workers, n_seeds)) as pool:
        runs = list(pool.map(_run, tasks))
    frames = pd.concat([r["frame"] for r in runs])
    ids = frames.asset_id.iloc[:len(runs[0]["frame"])].to_numpy()
    days = np.arange(-WINDOW[0], WINDOW[1])
    daily = {k: pd.DataFrame(np.mean([r["daily"][k] for r in runs], axis=0).T, index=days, columns=ids)
             for k in ("base", "storm")}
    result = {"assets": assets_table(case, frames), "runs": frames, "daily": daily}
    pd.to_pickle(result, cache)
    return result


def assets_table(case: str, frames: pd.DataFrame) -> pd.DataFrame:
    """Per asset: wind, damage, downtime and the storm's loss (mean over seeds, USD)."""
    from analysis import data
    from prisk import experiment

    a = data.assets().drop_duplicates("asset_id").set_index("asset_id")
    p = experiment.Parameters(**BASE)
    w = winds(case)
    frames = frames.assign(loss=frames.capital + frames.disruption)
    g = frames.groupby("asset_id")
    t = g[["capital", "disruption", "direct", "upstream", "downstream", "lost_days", "loss"]].mean()
    t["disruption_se"] = g.disruption.sem()
    t["loss_se"] = g.loss.sem()
    t = t.join(a[["name", "product", "longitude", "latitude", "production", "type", "in_supply_chain"]])
    t["wind"] = w.reindex(t.index).fillna(0.0)
    # damage and downtime by the model's rules (Emanuel 2011, downtime curve, port closures)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, objs, _ = experiment.build_network(p)
    rules = {aid: o.tc_impact_parameters(float(t.wind.get(aid, 0.0))) for aid, o in zip(assets["asset_id"], objs)}
    t["damage_fraction"] = [rules.get(i, (0.0, 0))[0] if t.wind[i] > 17.5 else 0.0 for i in t.index]
    t["downtime"] = [rules.get(i, (0.0, 0))[1] if t.wind[i] > 17.5 else 0 for i in t.index]
    t["replacement_value"] = [next((o.replacement_cost for aid, o in zip(assets["asset_id"], objs) if aid == i), np.nan)
                              for i in t.index]
    t["hit"] = t.wind > 17.5
    t["significant"] = (t.loss.abs() > 2 * t.loss_se.fillna(0)) & (t.loss.abs() > 1e4)
    # lost generation of power plants: days of normal output x MW x load factor x 24 h (GWh = MU)
    power = t["type"] == "power"
    t["lost_mu"] = np.where(power, t.lost_days * t.production * p.power_load_factor * 24 / 1000, np.nan)
    return t.reset_index().sort_values("loss", ascending=False)


def summary(case: str) -> dict:
    """Totals of the storm (USD million; mean and 90% interval over the paired seeds): capital damage, lost
    output at the assets hit (direct) and at the other assets of the network (supply chain)."""
    r = replay(case)
    t = r["assets"].set_index("asset_id")
    runs = r["runs"].join(t[["hit", "in_supply_chain"]], on="asset_id")
    runs = runs[runs.in_supply_chain.astype(bool)]
    per_seed = runs.groupby(["seed", "hit"]).apply(
        lambda f: pd.Series({"capital": f.capital.sum(), "disruption": f.disruption.sum()}),
        include_groups=False).unstack("hit").fillna(0.0) / 1e6
    totals = pd.DataFrame({
        "capital": per_seed[("capital", True)],
        "direct": per_seed[("disruption", True)],
        "supply_chain": per_seed.get(("disruption", False), 0.0),
    })
    totals["total"] = totals.sum(1)
    out = {}
    for k in totals:  # mean over the paired seeds and its 90% interval
        out[k] = totals[k].mean()
        out[k + "_se"] = totals[k].sem()
        out[k + "_lo"], out[k + "_hi"] = out[k] - 1.645 * out[k + "_se"], out[k] + 1.645 * out[k + "_se"]
    rest = t[~t.hit & t.in_supply_chain.astype(bool)]
    out.update({
        "assets_hit": int((t.hit & t.in_supply_chain.astype(bool)).sum()),
        "assets_damaged": int(((t.damage_fraction > 0) & t.in_supply_chain.astype(bool)).sum()),
        "assets_losing": int((rest.significant & (rest.loss > 0)).sum()),
        "assets_gaining": int((rest.significant & (rest.loss < 0)).sum()),
    })
    return out


def comparison(case: str) -> pd.DataFrame:
    """Reported vs model, in the reported units (USD million at the year's rate, MU, days)."""
    c = CASES[case]
    t = replay(case)["assets"].set_index("asset_id")
    rows = []
    for r in REPORTED[case]:
        if r["asset"] == "region":
            sel = t[t.hit & t.in_supply_chain.astype(bool)]
        elif r["asset"].startswith("port:"):
            sel = t[t.name.str.startswith(r["asset"].split(":", 1)[1] + " Port") & (t["type"] == "terminal")]
        else:
            sel = t.loc[[r["asset"]]]
        kind = r["kind"]
        reported = r.get("value", r.get("inr_crore", np.nan) * 1e7 / c["inr_per_usd"] / 1e6
                         if "inr_crore" in r else np.nan)
        if kind in ("capital_td", "loss_td"):  # the grid is not in the model: reported for context only
            model = np.nan
            unit = "USD m"
        elif kind == "capital":
            model = sel.capital.sum() / 1e6
            unit = "USD m"
        elif kind == "capital_and_loss":
            model = (sel.capital.sum() + sel.disruption.sum()) / 1e6
            unit = "USD m"
        elif kind == "generation_mu":
            model = sel.lost_mu.sum()
            unit = "GWh"
        elif kind == "days":
            model = sel.downtime.max()
            unit = "days"
        rows.append({"item": r["item"], "unit": unit, "reported": reported, "model": model,
                     "assets": ", ".join(sel.name.head(4)) if r["asset"] != "region" else f"{len(sel)} assets hit",
                     "source": r["source"]})
    return pd.DataFrame(rows)


def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}
    for case in CASES:
        r = replay(case)
        r["assets"].to_csv(OUT / f"{case}_assets.csv", index=False)
        comparison(case).to_csv(OUT / f"{case}_comparison.csv", index=False)
        s = summary(case)
        tag = case.capitalize()
        macros.update({
            f"cs{tag}Hit": f"{s['assets_hit']}", f"cs{tag}Damaged": f"{s['assets_damaged']}",
            f"cs{tag}Capital": f"{s['capital']:.1f}", f"cs{tag}Direct": f"{s['direct']:.1f}",
            f"cs{tag}SupplyChain": f"{s['supply_chain']:.1f}", f"cs{tag}Total": f"{s['total']:.1f}",
            f"cs{tag}SupplyChainLo": f"{s['supply_chain_lo']:.1f}", f"cs{tag}SupplyChainHi": f"{s['supply_chain_hi']:.1f}",
            f"cs{tag}Losing": f"{s['assets_losing']}", f"cs{tag}Gaining": f"{s['assets_gaining']}",
        })
        if case == "hudhud":  # model over reported at NTPC Simhadri (capital damage, downtime)
            cmp = comparison(case).set_index("item")
            for item, key in [("Simhadri: repair cost", "Damage"), ("Simhadri: shutdown", "Downtime")]:
                macros[f"csSimhadri{key}Ratio"] = f"{cmp.loc[item, 'model'] / cmp.loc[item, 'reported']:.0f}"
        rows = []
        for r in comparison(case).itertuples():
            fmt = (lambda v: f"{v:,.0f}") if r.unit in ("GWh", "days") or np.nanmax([abs(r.reported), abs(r.model)]) >= 100 \
                else (lambda v: f"{v:,.1f}")
            model = "not modelled" if np.isnan(r.model) else fmt(r.model)
            rows.append(f"{r.item} & {r.unit} & {fmt(r.reported)} & {model} \\\\")
        (paths.TABLES / f"case_{case}.tex").write_text("% generated by analysis/case_studies.py\n" + "\n".join(rows) + "\n")
    macros["csSeeds"] = f"{N_SEEDS}"
    path = paths.TABLES / "case_studies.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("% generated by analysis/case_studies.py\n"
                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


def main() -> None:
    pd.set_option("display.width", 220)
    for case in CASES:
        r = replay(case)
        cols = ["name", "type", "wind", "damage_fraction", "lost_days", "capital", "direct", "upstream",
                "downstream", "disruption", "lost_mu"]
        print(case, summary(case))
        print(r["assets"][r["assets"].loss.abs() > 1e4][cols].head(25).round(2).to_string(index=False))
        print(comparison(case).round(2).to_string(index=False))
    write_outputs()


if __name__ == "__main__":
    main()
