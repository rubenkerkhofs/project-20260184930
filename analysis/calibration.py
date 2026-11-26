"""Model output against real data (the calibration section of the slides).

Each function returns the model side and the observed side of one comparison. The
model side is Monte Carlo: production, stocks and hazards are simulated, so every
comparison reports the median and the 5-95% range over runs (or over 25-year blocks
of simulated hazards, the length of the observed flood record).

* Coal flows and stocks: ``N_RUNS`` runs of the base-case network under present-day
  hazards with medium protection (25-year floods, the current Indian average),
  3 years each (``mc_paths``).
* Floods and cyclones: the hazard models alone, ``HAZARD_YEARS`` years, present climate.

Observed data:
* Ministry of Coal, Energy Cell Annual Report 2023-24: monthly coal production and
  consumption (data/raw/seasonality/coal_monthly.csv);
* Central Electricity Authority: monthly coal stock norms (days; only the months
  quoted in the press are known: September and February-March);
* EM-DAT (CRED): flood disasters in India, 2000-2024 (data/external/emdat);
* IBTrACS v04r01: North Indian Ocean storms 1980-2025 (the original tracks of the
  cyclone event set).

Usage::

    python -m analysis.calibration     # prints every comparison, writes the macros
"""

import contextlib
import io
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from prisk import paths

MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_OF_DAY = np.repeat(np.arange(1, 13), MONTH_DAYS)  # day of year (0-364) -> month
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
N_RUNS, RUN_YEARS, PROTECTION = 100, 3, 25
HAZARD_YEARS, BLOCK_YEARS = 1000, 25
CACHE = paths.RESULTS / "calibration"
# model configuration of the coal-flow calibration (pithead stocks under evaluation, section 21)
COAL_CALIBRATION = ()  # the base case (pithead stocks on)

# CEA coal stock norms (days of consumption), revised methodology 2022, as quoted in the press
# (Business Standard, 21 September 2026): lowest in September, highest in February-March.
CEA_NORMS = pd.DataFrame({"month": [2, 3, 9], "non_pithead": [26, 26, 20], "pithead": [17, 17, 12]})

# EM-DAT spells some states by their former names
STATE_ALIASES = {"Odisha": ["Orissa"], "Uttarakhand": ["Uttaranchal"], "Puducherry": ["Pondicherry"]}


def month_of(day) -> np.ndarray:
    return MONTH_OF_DAY[np.asarray(day, dtype=int) % 365]


def band(frame: pd.DataFrame) -> pd.DataFrame:
    """Median and 5-95% range over the columns' runs (rows: categories, columns: runs)."""
    return pd.DataFrame({"median": frame.median(axis=1), "lo": frame.quantile(0.05, axis=1),
                         "hi": frame.quantile(0.95, axis=1)})


# ============================================================================= coal
def _one_run(task) -> dict:
    """One run of the network under present-day hazards: monthly means and plants' September stock."""
    from prisk import experiment
    from prisk.asset import CoalMine, PowerPlant

    seed, overrides = task
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = experiment.Parameters(seed=int(seed), time_horizon=RUN_YEARS, flood_protection=PROTECTION,
                                       **dict(overrides))
        assets, objs, firms = experiment.build_network(params)
        experiment.simulate(params, assets, objs, firms)
    ids = dict(zip(map(id, objs), assets["asset_id"]))
    plants = [a for a in objs if isinstance(a, PowerPlant) and a.recipe]
    mines = [a for a in objs if isinstance(a, CoalMine)]
    day = np.arange(365 * RUN_YEARS)
    keep = day >= 30  # start-up
    month = month_of(day[keep])
    burn = np.array([sum(a.recipe.values()) * a.capacity.current for a in plants])
    stock_days = np.array([a.input_stock_history for a in plants]).T[keep] / burn

    def by_month(series):
        return pd.Series(series).groupby(month).mean().to_numpy()

    plant_out = np.array([a.production_history for a in plants]).T.sum(1)
    mine_out = np.array([a.production_history for a in mines]).T.sum(1)
    stock_all = np.array([a.input_stock_history for a in plants]).T / burn
    fleet = (stock_all * burn).sum(1) / burn.sum()
    below = (stock_all < 7).mean(1)

    def weekly(series, relative=False):
        """One path per simulated year: weekly means (52 weeks), relative to that year's mean if asked."""
        paths_ = []
        for y in range(1 if RUN_YEARS > 1 else 0, RUN_YEARS):  # the first year starts from the initial state
            year = series[365 * y: 365 * y + 364].reshape(52, 7).mean(1)
            paths_.append(year / year.mean() if relative else year)
        return paths_

    return {
        "seed": int(seed),
        "burn": by_month(plant_out[keep]), "mines": by_month(mine_out[keep]),
        "stock": by_month(fleet[keep]), "below_7": by_month(below[keep]),
        "september": dict(zip([ids[id(a)] for a in plants], stock_days[month == 9].mean(0))),
        "weekly": {"burn": weekly(plant_out, True), "mines": weekly(mine_out, True), "stock": weekly(fleet),
                   "below_7": weekly(below)},
    }


@lru_cache(maxsize=None)
def mc_paths(n_runs: int = N_RUNS, workers: int = 20, overrides: tuple = ()) -> dict:
    """Monthly coal burn, mine output, stocks and plants below 7 days (12 x runs each), and the
    September stock of every plant (plants x runs). Cached in results/calibration/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = "".join(f"_{k}-{v}" for k, v in overrides)
    cache = CACHE / f"mc_paths_{n_runs}_v4{tag}.pkl"  # v4: observed plant stocks (section 28)
    if cache.exists():
        return pd.read_pickle(cache)
    with ProcessPoolExecutor(min(workers, n_runs)) as pool:
        runs = list(pool.map(_one_run, [(seed, overrides) for seed in range(1, n_runs + 1)]))
    months = range(1, 13)
    out = {key: pd.DataFrame({r["seed"]: r[key] for r in runs}, index=months)
           for key in ("burn", "mines", "stock", "below_7")}
    for key in ("burn", "mines"):  # relative to each run's annual mean
        out[key] = out[key] / out[key].mean()
    out["september"] = pd.DataFrame({r["seed"]: r["september"] for r in runs})
    # weekly paths, one column per run and simulated year
    out["weekly"] = {key: pd.DataFrame({f"{r['seed']}-{y}": path for r in runs
                                        for y, path in enumerate(r["weekly"][key])})
                     for key in ("burn", "mines", "stock", "below_7")}
    pd.to_pickle(out, cache)
    return out


def coal_months(overrides: tuple = ()) -> dict:
    """Monthly plant coal burn and mine output (relative to the annual mean): model band vs
    Ministry of Coal."""
    from prisk import seasonality

    mc, obs = mc_paths(overrides=overrides), seasonality.monthly()
    return {"burn": band(mc["burn"]).assign(observed=obs["consumption"]),
            "mines": band(mc["mines"]).assign(observed=obs["production"])}


def observed_stocks() -> pd.DataFrame:
    """CEA daily coal stock reports (scripts/build_plant_stocks.py), per calendar month over the report
    dates: fleet stock (total stock / total requirement at the month's PLF, days) and share of stations
    below 7 days, median and range across the report dates."""
    t = pd.read_parquet(paths.require(paths.PLANT_STOCKS / "cea_stations.parquet"))
    t = t[(t.section == "A") & (t.plf > 0.05) & t.days_of_stock.notna()]
    per_date = t.groupby("date").apply(lambda g: pd.Series({
        "fleet": g.total.sum() / g.daily_req_plf.sum(), "below_7": (g.days_of_stock < 7).mean()}))
    per_date["month"] = pd.to_datetime(per_date.index).month
    return per_date.groupby("month").agg(fleet=("fleet", "median"), fleet_lo=("fleet", "min"),
                                         fleet_hi=("fleet", "max"), below_7=("below_7", "median"),
                                         below_7_lo=("below_7", "min"), below_7_hi=("below_7", "max"))


def stock_months() -> dict:
    """Average plant stock (days of normal burn) and share of plants below 7 days, by month."""
    mc = mc_paths()
    return {"stock": band(mc["stock"]), "below_7": band(mc["below_7"])}


def plant_september_stock() -> pd.DataFrame:
    """Median September stock of every plant, with its location."""
    from prisk import experiment

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, *_ = experiment.load_tables(experiment.Parameters())
    sep = mc_paths()["september"].median(axis=1).rename("stock_days")
    return assets.set_index("asset_id")[["name", "latitude", "longitude", "capacity"]].join(sep, how="inner")


def coal_flows() -> pd.DataFrame:
    """Annual coal flows of the modelled network (Mt) next to national figures."""
    from prisk import experiment

    params = experiment.Parameters()
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, *_ = experiment.load_tables(params)
    kind = assets["product"].map(experiment.asset_kind)
    flow = experiment.physical_output(assets, params) / 1e6
    rows = [
        ("Coal burnt by plants (Mt/yr)", flow[kind == "power"].sum(), 776.8, "power sector, FY2022-23 (Coal Insights)"),
        ("Coal produced by mines (Mt/yr)", flow[kind == "mine"].sum(), 997.0, "all-India production, FY2023-24 (MoC)"),
        ("Coal handled by terminals (Mt/yr)", flow[kind == "terminal"].sum(), 268.2, "coal imports, FY2023-24 (MoC)"),
    ]
    out = pd.DataFrame(rows, columns=["item", "model", "national", "source"])
    out["share"] = out.model / out.national
    return out


def link_flows() -> pd.DataFrame:
    """Annual coal flow (Mt) on every supply link, with the coordinates of both ends."""
    from prisk import experiment

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, _, _, links, _ = experiment.load_tables(experiment.Parameters())
    pos = assets.set_index("asset_id")[["latitude", "longitude"]]
    out = links[["client", "supplier", "tonnes"]].copy()
    out["mt"] = out.pop("tonnes") / 1e6
    for end in ("client", "supplier"):
        out[f"{end}_lat"] = out[end].map(pos.latitude)
        out[f"{end}_lon"] = out[end].map(pos.longitude)
    return out


# ============================================================================= hazards
def _assets_gdf():
    import geopandas as gpd

    from prisk import experiment

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, _, _ = experiment.build_network(experiment.Parameters())
    return gpd.GeoDataFrame(assets, geometry=gpd.points_from_xy(assets.longitude, assets.latitude), crs="EPSG:4326")


@lru_cache(maxsize=None)
def simulated_hazards(years: int = HAZARD_YEARS, seed: int = 7) -> tuple:
    """Cyclones (day, category) and floods (day, basin, return period) of the hazard models
    alone, present climate, ``years`` years. Cached in results/calibration/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"hazards_{years}_{seed}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    from prisk import experiment
    from prisk.tropical_cyclone import TropicalCycloneSim
    from prisk.utils import return_period_bin_rates

    np.random.seed(seed)
    sim = TropicalCycloneSim(assets=_assets_gdf(), asset_objects=[], random_seed=seed)
    sid_category = {sid: cat for cat, g in sim.tracks_by_category.items() for sid in g["sid"]}
    seen = []
    original = sim._track_impact

    def record(sid):
        seen.append(sid_category[sid])
        return original(sid)

    sim._track_impact = record
    sim.simulate(time_horizon=years * 365, kernel=None)
    cyclones = pd.DataFrame({"day": sim.event_times, "category": seen})
    model = experiment.flood_model()
    entries = model.cyclone_entries(sim.event_times, sim.event_tracks)
    floods = pd.concat([model.events(rate, years, entries, rp)
                        for rp, rate in return_period_bin_rates(experiment.RETURN_PERIODS).items()])
    out = (cyclones, floods[["day", "basin", "return_period", "hawkes"]].reset_index(drop=True), years)
    pd.to_pickle(out, cache)
    return out


def _blocks(days: pd.Series, years: int) -> pd.Series:
    return (np.asarray(days) // (365 * BLOCK_YEARS)).clip(max=years // BLOCK_YEARS - 1)


def _shares_by_block(keys: pd.Series, days: pd.Series, years: int, index) -> pd.DataFrame:
    """Share of events per key (e.g. month) in each 25-year block (rows: keys, columns: blocks)."""
    frame = pd.DataFrame({"key": np.asarray(keys), "block": _blocks(days, years)})
    counts = frame.groupby(["key", "block"]).size().unstack(fill_value=0).reindex(index, fill_value=0)
    return counts / counts.sum()


@lru_cache(maxsize=None)
def emdat() -> pd.DataFrame:
    table = pd.read_excel(paths.EXTERNAL / "emdat" / "emdat-floods.xlsx")
    return table[(table["Disaster Type"] == "Flood") & (table["ISO"] == "IND")].reset_index(drop=True)


def flood_months() -> pd.DataFrame:
    """Share of floods starting in each month: simulated (median and 5-95% over 25-year blocks)
    vs EM-DAT India."""
    _, floods, years = simulated_hazards()
    sim = band(_shares_by_block(month_of(floods.day), floods.day, years, range(1, 13)))
    e = emdat()
    obs = e["Start Month"].dropna().astype(int).value_counts(normalize=True)
    out = sim.assign(emdat=obs.reindex(range(1, 13)).fillna(0.0))
    out.attrs["emdat_events"] = int(e["Start Month"].notna().sum())
    out.attrs["emdat_years"] = (int(e["Start Year"].min()), int(e["Start Year"].max()))
    return out


@lru_cache(maxsize=None)
def basin_states() -> dict:
    """States overlapping each flood-model basin (at least 10% of the basin's area)."""
    import geopandas as gpd

    from analysis.figures import outlines
    from prisk import experiment

    basins = experiment._basins()
    model_basins = set(experiment.flood_model().basins)
    basins = basins[basins.HYBAS_ID.astype(int).isin(model_basins)].to_crs(6933)
    states = outlines()[1][["name", "geometry"]].to_crs(6933)
    pieces = gpd.overlay(basins[["HYBAS_ID", "geometry"]], states, how="intersection")
    pieces["share"] = pieces.area / pieces.HYBAS_ID.map(basins.set_index("HYBAS_ID").area)
    pieces = pieces[pieces.share >= 0.1]
    return pieces.groupby(pieces.HYBAS_ID.astype(int))["name"].apply(lambda s: sorted(set(s))).to_dict()


def flood_states(top: int = 18) -> pd.DataFrame:
    """Share of floods that touch each state: simulated floods of 25-year or more (median and
    5-95% over 25-year blocks) vs EM-DAT (states named in the event's location)."""
    from analysis.figures import outlines

    names = sorted(outlines()[1]["name"].dropna())
    e = emdat()
    text = (e["Location"].fillna("") + " " + e["Admin Units"].fillna("")).str.lower()
    obs = {}
    for state in names:
        keys = [state] + STATE_ALIASES.get(state, [])
        obs[state] = text.apply(lambda t: any(k.lower() in t for k in keys)).mean()
    obs = pd.Series(obs)
    _, floods, years = simulated_hazards()
    big = floods[floods.return_period >= 25]
    states = basin_states()
    rows = [(s, d) for b, d in zip(big.basin.astype(int), big.day) for s in states.get(b, [])]
    frame = pd.DataFrame(rows, columns=["state", "day"])
    blocks = big.assign(block=_blocks(big.day, years)).groupby("block").size()
    counts = frame.assign(block=_blocks(frame.day, years)).groupby(["state", "block"]).size().unstack(fill_value=0)
    sim = band(counts.reindex(names, fill_value=0) / blocks)
    out = sim.assign(emdat=obs).sort_values("emdat", ascending=False).head(top)
    return out


def cyclone_rates() -> pd.DataFrame:
    """Storms per year by category: simulated (median and 5-95% over 25-year blocks) vs IBTrACS."""
    cyclones, _, years = simulated_hazards()
    frame = cyclones.assign(block=_blocks(cyclones.day, years))
    counts = frame.groupby(["category", "block"]).size().unstack(fill_value=0) / BLOCK_YEARS
    obs = pd.read_csv(paths.TC_ANNUAL_RATES).set_index("category")["annual_rate"]
    return band(counts).assign(ibtracs=obs)


def cyclone_months() -> pd.DataFrame:
    """Share of storms (category 1 and above) in each month: simulated vs IBTrACS."""
    cyclones, _, years = simulated_hazards()
    strong = cyclones[cyclones.category >= 1]
    sim = band(_shares_by_block(month_of(strong.day), strong.day, years, range(1, 13)))
    cat = pd.read_parquet(paths.TC_CATALOGUE)
    orig = cat[cat.orig_event_flag & (cat.category >= 1)]
    obs = orig.time.dt.month.value_counts(normalize=True)
    return sim.assign(ibtracs=obs.reindex(range(1, 13)).fillna(0.0))


# ============================================================================= cyclone backtest
# Documented outages after three cyclones (press reports; REVISION_NOTES.md section 22):
# (storm, IBTrACS sid, asset name, documented downtime)
CYCLONE_EVENTS = [
    ("Hudhud 2014", "2014279N11096", "Simhadri power station", "4 days to restart; full output after about 18 (grid)"),
    ("Hudhud 2014", "2014279N11096", "Visakhapatnam Port Coal Terminal", "cargo again after about 4 days"),
    ("Fani 2019", "2019116N02090", "Paradip Port Coal Terminal", "port shut (restart date not reported)"),
    ("Fani 2019", "2019116N02090", "Dhamra Port Coal Terminal", "port shut (restart date not reported)"),
    ("Biparjoy 2023", "2023156N10067", "Mundra Port Coal Terminal", "closed about 4-5 days (13-17 June)"),
    ("Biparjoy 2023", "2023156N10067", "Tata Mundra Ultra Mega Power Project", "no report found"),
]


def cyclone_backtest() -> pd.DataFrame:
    """Model wind at the asset for the observed track of each storm, and the model's damage and
    downtime with the submitted rule (wind curve only) and the revised one (ports close under a
    cyclone warning)."""
    from prisk import experiment
    from prisk.asset import CoalTerminal
    from prisk.tropical_cyclone import TropicalCycloneSim

    g = _assets_gdf().reset_index(drop=True)
    sim = TropicalCycloneSim(assets=g, asset_objects=[], random_seed=1)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, objs, _ = experiment.build_network(experiment.Parameters())
    by_name = {o.name: o for o in objs}
    rows = []
    for storm, sid, name, documented in CYCLONE_EVENTS:
        _, cid, wind = sim._track_impact(sid)
        w = dict(zip(cid.astype(int), wind))
        idx = g.index[g.name == name]
        v = float(w.get(int(idx[0]), 0.0)) if len(idx) else 0.0
        asset = by_name[name]
        damage, revised = asset.tc_impact_parameters(v)
        submitted = 0 if v < 25.7 else int(np.ceil(61.96 / (1 + np.exp(-0.1036 * (v - 69.21)))))
        rows.append({"storm": storm, "asset": name, "kind": "terminal" if isinstance(asset, CoalTerminal) else "plant",
                     "wind": v, "damage": 100 * damage, "submitted": submitted, "revised": revised,
                     "documented": documented})
    return pd.DataFrame(rows)


def _closure_days(task) -> float:
    seed, overrides = task
    from prisk import experiment

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = experiment.Parameters(seed=int(seed), **dict(overrides))
        assets, objs, firms = experiment.build_network(p)
        experiment.simulate(p, assets, objs, firms)
    days = sum(e - s for o in objs for iv in o.rail_closures.values() for s, e in iv)
    links = sum(len(o.suppliers) for o in objs)
    return days / links / p.time_horizon


@lru_cache(maxsize=None)
def rail_closure_days(n_runs: int = 20, workers: int = 20) -> dict:
    """Closure days per supply link and year (present climate, low protection): floods only, and
    floods and cyclones. Cached in results/calibration/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"rail_closure_days_{n_runs}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    out = {}
    with ProcessPoolExecutor(min(workers, n_runs)) as pool:
        for label, ov in [("floods", (("rail_cyclone_closures", False),)), ("both", ())]:
            out[label] = float(np.mean(list(pool.map(_closure_days, [(s, ov) for s in range(1, n_runs + 1)]))))
    pd.to_pickle(out, cache)
    return out


def write_backtest_table() -> Path:
    """results/tables/cyclone_backtest.tex: rows of the calibration slide."""
    t = cyclone_backtest()
    short = {"Simhadri power station": "Simhadri plant", "Visakhapatnam Port Coal Terminal": "Visakhapatnam port",
             "Paradip Port Coal Terminal": "Paradip port", "Dhamra Port Coal Terminal": "Dhamra port",
             "Mundra Port Coal Terminal": "Mundra port", "Tata Mundra Ultra Mega Power Project": "Tata Mundra plant"}
    lines = [f"{r.storm} & {short.get(r.asset, r.asset)} & {r.wind:.1f} & {r.revised:.0f} & "
             f"{r.documented.replace('-', '--')} \\\\" for r in t.itertuples()]
    path = paths.TABLES / "cyclone_backtest.tex"
    path.write_text("% generated by analysis/calibration.py\n" + "\n".join(lines) + "\n")
    return path


# ============================================================================= macros
def write_macros() -> Path:
    """results/tables/calibration.tex: the numbers quoted in the calibration slides."""
    flows = coal_flows().set_index("item")
    stocks = stock_months()
    floods = flood_months()
    rates = cyclone_rates()
    coal = coal_months(COAL_CALIBRATION)

    def row(prefix):
        return flows[flows.index.str.startswith(prefix)].iloc[0]

    macros = {
        "calRuns": f"{N_RUNS}", "calRunYears": f"{RUN_YEARS}", "calHazardYears": f"{HAZARD_YEARS:,}",
        "calBurn": f"{row('Coal burnt').model:.0f}", "calBurnNational": f"{row('Coal burnt').national:.0f}",
        "calBurnShare": f"{100 * row('Coal burnt').share:.0f}",
        "calMines": f"{row('Coal produced').model:.0f}", "calMinesNational": f"{row('Coal produced').national:.0f}",
        "calMinesShare": f"{100 * row('Coal produced').share:.0f}",
        "calTerminals": f"{row('Coal handled').model:.0f}",
        "calTerminalsNational": f"{row('Coal handled').national:.0f}",
        "calTerminalsShare": f"{100 * row('Coal handled').share:.0f}",
        "calStockMay": f"{stocks['stock']['median'].loc[5]:.1f}",
        "calStockSep": f"{stocks['stock']['median'].loc[9]:.1f}",
        "calStockSepLo": f"{stocks['stock']['lo'].loc[9]:.1f}", "calStockSepHi": f"{stocks['stock']['hi'].loc[9]:.1f}",
        "calBelowSep": f"{100 * stocks['below_7']['median'].loc[9]:.0f}",
        "calFloodMonsoonSim": f"{100 * floods['median'].loc[6:9].sum():.0f}",
        "calFloodMonsoonObs": f"{100 * floods.emdat.loc[6:9].sum():.0f}",
        "calEmdatEvents": f"{floods.attrs['emdat_events']}",
        "calEmdatFirst": f"{floods.attrs['emdat_years'][0]}", "calEmdatLast": f"{floods.attrs['emdat_years'][1]}",
        "calStrongSim": f"{rates['median'].loc[1:].sum():.2f}", "calStrongObs": f"{rates.ibtracs.loc[1:].sum():.2f}",
        "calBurnSepModel": f"{coal['burn']['median'].loc[9]:.2f}", "calBurnSepObs": f"{coal['burn'].observed.loc[9]:.2f}",
        "calMinesMarModel": f"{coal['mines']['median'].loc[3]:.2f}",
        "calMinesMarObs": f"{coal['mines'].observed.loc[3]:.2f}",
        "calMinesOctModel": f"{coal['mines']['median'].loc[10]:.2f}",
        "calMinesOctObs": f"{coal['mines'].observed.loc[10]:.2f}",
        "calRailFloodDays": f"{rail_closure_days()['floods']:.2f}",
        "calRailAllDays": f"{rail_closure_days()['both']:.2f}",
        "calRailCycloneShare": f"{100 * (1 - rail_closure_days()['floods'] / rail_closure_days()['both']):.0f}",
    }
    path = paths.TABLES / "calibration.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("% generated by analysis/calibration.py\n"
                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    return path


def main() -> None:
    pd.set_option("display.width", 160)
    print(coal_flows().round(2).to_string(index=False))
    for key, frame in {**coal_months(), **stock_months()}.items():
        print(key)
        print(frame.round(3).to_string())
    print(flood_months().round(3).to_string())
    print(flood_states().round(3).to_string())
    print(cyclone_rates().round(3).to_string())
    print(cyclone_months().round(3).to_string())
    print(cyclone_backtest().round(1).to_string(index=False))
    print(write_backtest_table())
    print(write_macros())


if __name__ == "__main__":
    main()
