"""Inputs of the tables and figures: simulation results and asset metadata.

Results are only read if their provenance manifest matches the current code,
data and parameters (``prisk.provenance``); stale results raise. While a run is
in progress, experiments with fewer seeds than configured are used as they are
(``n_seeds`` is reported with every statistic), so intermediate tables and
figures can be produced.

Portfolio metric (as in the submitted manuscript): the exposure-weighted asset
impact over the assets in the coal supply chain (clients or suppliers of a
supply-chain link),

    L = - sum_i (replacement_costs_i + business_disruption_i) / sum_i exposure_i,

per Monte Carlo run, in percent of the portfolio value. business_disruption
splits into direct disruptions (the asset's own downtime) and upstream and
downstream supply-chain shocks, so L = direct + supply chain with

    direct       = - sum_i (replacement_costs_i + direct_disruptions_i) / sum_i exposure_i
    supply chain = - sum_i (upstream_shocks_i + downstream_shocks_i) / sum_i exposure_i
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from analysis import store
from prisk import paths, provenance

CONFIG = paths.ROOT / "config" / "experiments.yaml"
COMPONENTS = ["replacement_costs", "direct_disruptions", "upstream_shocks", "downstream_shocks",
              "business_disruption", "exposure"]


@lru_cache(maxsize=None)
def config() -> dict:
    return provenance.load_config(CONFIG)


def parameters(name: str) -> dict:
    return provenance.experiment_parameters(config(), name)


@lru_cache(maxsize=None)
def workbook() -> dict:
    return pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name=None)


@lru_cache(maxsize=None)
def assets() -> pd.DataFrame:
    """Asset table with type (power / mine / terminal) and supply-chain membership."""
    table = workbook()["assets"].copy()
    table["type"] = np.select([table["product"].eq("power"), table["product"].str.startswith("terminal")],
                              ["power", "terminal"], "mine")
    links = workbook()["supply chain"]
    members = set(links.client) | set(links.supplier)
    table["in_supply_chain"] = table.asset_id.isin(members)
    degree = pd.concat([links.client, links.supplier]).value_counts()
    table["degree"] = table.asset_id.map(degree).fillna(0).astype(int)
    return table


@lru_cache(maxsize=None)
def supply_chain_links() -> pd.DataFrame:
    return workbook()["supply chain"]


@lru_cache(maxsize=None)
def flood_depths() -> pd.DataFrame:
    table = pd.read_csv(paths.FLOOD_DEPTHS)
    table.columns = [int(c) if c.isdigit() else c for c in table.columns]
    return table


def available(name: str) -> int:
    """Number of seeds with current results (0 if empty); raises on stale results."""
    state = provenance.status(name, parameters(name))
    if state == "stale":
        raise RuntimeError(f"results of {name} are stale; rerun scripts/run_experiments.py -e {name}")
    if state == "empty":
        return 0
    return len(list((paths.ASSET_RESULTS / name).glob("*.parquet")))


@lru_cache(maxsize=None)
def portfolio(name: str) -> pd.DataFrame:
    """One row per Monte Carlo run: portfolio loss L and its components (percent)."""
    if available(name) == 0:
        raise FileNotFoundError(f"no results for {name}")
    ids = assets().drop_duplicates("name").set_index("name").asset_id
    members = set(assets().loc[assets().in_supply_chain, "asset_id"])
    frame = store.update(name)
    frame = frame[frame.asset.astype(str).map(ids).isin(members)]
    runs = frame.groupby("seed")[COMPONENTS].sum()
    scale = -100.0 / runs.exposure
    out = pd.DataFrame({
        "loss": (runs.replacement_costs + runs.business_disruption) * scale,
        "direct": (runs.replacement_costs + runs.direct_disruptions) * scale,
        "supply_chain": (runs.upstream_shocks + runs.downstream_shocks) * scale,
        "replacement": runs.replacement_costs * scale,
        "value": runs.exposure,  # portfolio value (USD)
    })
    return out


def bootstrap(values: np.ndarray, statistic, n: int = 2000, level: float = 0.9, seed: int = 1) -> tuple:
    """Percentile bootstrap interval of ``statistic(values)``."""
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n, len(values)), replace=True)
    stats = np.apply_along_axis(statistic, 1, draws)
    lo, hi = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def var(values, q: float) -> float:
    """Lower q-quantile of the (negative) loss distribution, as in the manuscript's Q5 / Q1."""
    return float(np.quantile(values, q))


def es(values, q: float) -> float:
    """Mean of the runs at or below the q-quantile (expected shortfall)."""
    values = np.asarray(values)
    return float(values[values <= np.quantile(values, q)].mean())


def summary(name: str) -> dict:
    """Statistics of the portfolio loss of one experiment (percent)."""
    loss = portfolio(name).loss.to_numpy()
    out = {"experiment": name, "n_seeds": len(loss), "mean": loss.mean(), "median": float(np.median(loss)),
           "q5": var(loss, 0.05), "q1": var(loss, 0.01), "es5": es(loss, 0.05), "es1": es(loss, 0.01)}
    out["mean_lo"], out["mean_hi"] = bootstrap(loss, np.mean)
    out["q5_lo"], out["q5_hi"] = bootstrap(loss, lambda x: np.quantile(x, 0.05))
    out["q1_lo"], out["q1_hi"] = bootstrap(loss, lambda x: np.quantile(x, 0.01))
    return out


def tail_composition(name: str, q: float) -> dict:
    """Direct and supply-chain parts of the loss, averaged over the runs at or below the q-quantile."""
    runs = portfolio(name)
    tail = runs[runs.loss <= runs.loss.quantile(q)] if q < 1 else runs
    direct, sc = tail.direct.mean(), tail.supply_chain.mean()
    return {"loss": direct + sc, "direct": direct, "supply_chain": sc,
            "sc_share": sc / (direct + sc) if direct + sc else np.nan}


def network_effect(name: str, isolated: str, tail: float = 0.05, n_boot: int = 2000, seed: int = 1) -> dict:
    """Supply-chain contribution measured against the counterfactual without links.

    ``isolated`` runs the same hazard events (same seeds) with ``supply_chain_links``
    false, so per seed the supply-chain loss is loss(linked) - loss(isolated). Shares
    are of the mean loss over all runs and over the worst ``tail`` of the linked runs,
    with paired percentile-bootstrap intervals (90%). The label-based share (upstream +
    downstream shocks booked by the model) is reported for comparison.
    """
    linked, iso = portfolio(name), portfolio(isolated)
    seeds = linked.index.intersection(iso.index)
    linked, iso = linked.loc[seeds], iso.loc[seeds]
    effect = (linked.loss - iso.loss).to_numpy()
    loss = linked.loss.to_numpy()
    worst = loss <= np.quantile(loss, tail)

    def shares(idx):
        e, lo = effect[idx], loss[idx]
        w = lo <= np.quantile(lo, tail)
        return e.mean() / lo.mean(), e[w].mean() / lo[w].mean()

    rng = np.random.default_rng(seed)
    draws = np.array([shares(rng.integers(0, len(loss), len(loss))) for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
    business = loss - linked.replacement.to_numpy()
    return {
        "experiment": name, "isolated": isolated, "n_seeds": len(seeds),
        "mean": loss.mean(), "mean_isolated": iso.loss.mean(), "es5": loss[worst].mean(),
        "effect": effect.mean(), "effect_tail": effect[worst].mean(),
        "share": effect.mean() / loss.mean(), "share_tail": effect[worst].mean() / loss[worst].mean(),
        "share_lo": lo[0], "share_hi": hi[0], "share_tail_lo": lo[1], "share_tail_hi": hi[1],
        "share_of_business_disruption": effect.mean() / business.mean(),
        "label_share": linked.supply_chain.mean() / loss.mean(),
        "replacement": linked.replacement.mean(),
    }


def twins(scenario: str, protection: str) -> tuple:
    """(linked with rail, linked without rail, isolated) experiments of one cell of the main grid."""
    from analysis.tables import PROTECTIONS, main_name

    level = {v: k for k, v in PROTECTIONS.items()}[protection]
    return (main_name(scenario, level), f"{scenario}_{protection}_protection_norail",
            f"{scenario}_{protection}_protection_isolated")


def decomposition(name: str, norail: str, isolated: str, tail: float = 0.05) -> dict:
    """Loss split per run, paired on the same hazard events (percent of portfolio value, positive =
    loss): capital damage; business disruption of the assets themselves (``direct``, from the run
    without links); supply chain through commercial links (without rail minus without links); and
    through rail closures (with rail minus without rail). Means over all runs and over the worst
    ``tail`` share of runs (by total loss)."""
    a, b, c = portfolio(name), portfolio(norail), portfolio(isolated)
    seeds = a.index.intersection(b.index).intersection(c.index)
    a, b, c = a.loc[seeds], b.loc[seeds], c.loc[seeds]
    runs = pd.DataFrame({
        "capital": -c.replacement,
        "direct": -(c.loss - c.replacement),
        "commercial": -(b.loss - c.loss),
        "rail": -(a.loss - b.loss),
    })
    runs["total"] = runs.sum(axis=1)
    worst = runs[runs.total >= runs.total.quantile(1 - tail)]
    out = {"n_seeds": len(runs)}
    for label, frame in [("mean", runs), ("tail", worst)]:
        for col in ("capital", "direct", "commercial", "rail", "total"):
            out[f"{label}_{col}"] = frame[col].mean()
    # of which normal years: the loss of the same runs without floods, cyclones or coastal floods (monsoon
    # shortages of coal; part of the supply-chain components, not added to them)
    if available("nohazard"):
        normal = -portfolio("nohazard").loss.reindex(runs.index)
        out["mean_normal"], out["tail_normal"] = normal.mean(), normal.loc[worst.index].mean()
    else:
        out["mean_normal"] = out["tail_normal"] = np.nan
    return out


@lru_cache(maxsize=None)
def asset_states() -> pd.Series:
    """State (Natural Earth admin-1 name) of every asset, by asset_id."""
    import geopandas as gpd

    from analysis.figures import outlines

    a = assets().drop_duplicates("asset_id")
    pts = gpd.GeoDataFrame(a[["asset_id"]], geometry=gpd.points_from_xy(a.longitude, a.latitude), crs="EPSG:4326")
    joined = gpd.sjoin(pts, outlines()[1][["name", "geometry"]], how="left", predicate="within")
    return joined.drop_duplicates("asset_id").set_index("asset_id")["name"].fillna("Other")


def network_facts() -> dict:
    """Counts used to describe the supply-chain links (power plants as clients)."""
    links = supply_chain_links().drop_duplicates(["client", "supplier"])
    table = assets().set_index("asset_id")
    links = links.assign(label=links.supplier.map(table["product"]))
    per_plant = links.groupby("client").agg(suppliers=("supplier", "nunique"), labels=("label", "nunique"))
    return {"plants": len(per_plant),
            "single_supplier": int((per_plant.suppliers == 1).sum()),
            "multi_grade": int((per_plant.labels > 1).sum()),
            "links": len(links)}


# ----------------------------------------------------------------------------- alternative networks
@lru_cache(maxsize=None)
def network_ensemble(variant: str, fraction: float = 0.25, draws: int = 100) -> dict:
    """Statistics of the networks of an ensemble (prisk.network), averaged over its draws; the
    observed network for ``variant="observed"``."""
    from prisk import network

    links = supply_chain_links().drop_duplicates(["client", "supplier"]).reset_index(drop=True)
    members = set(links.client) | set(links.supplier)
    table = assets()
    table = table[table.asset_id.isin(members)].reset_index(drop=True)
    if variant == "observed":
        return network.summary(links, links, table)
    rows = [network.summary(network.perturb(links, table, variant, fraction, k), links, table) for k in range(draws)]
    return pd.DataFrame(rows).mean().to_dict()


def network_draw(name: str) -> pd.Series:
    """Network draw of every run of an experiment (seed % network_draws)."""
    p = parameters(name)
    seeds = portfolio(name).index.to_series()
    return seeds % p.get("network_draws", 100) if p.get("network_variant", "observed") != "observed" \
        else pd.Series(0, index=seeds.index)


def network_spread(name: str, isolated: str) -> dict:
    """Supply-chain share on each network of the ensemble (runs with the same draw): 5th, 50th and
    95th percentile across networks. The spread includes Monte Carlo noise (about seeds / 100 runs
    per network), so it is an upper bound on the variation due to the network."""
    linked, iso = portfolio(name), portfolio(isolated)
    seeds = linked.index.intersection(iso.index)
    frame = pd.DataFrame({"effect": (linked.loss - iso.loss).loc[seeds], "loss": linked.loss.loc[seeds],
                          "draw": network_draw(name).loc[seeds]})
    by = frame.groupby("draw")
    share = by.effect.mean() / by.loss.mean()
    if len(share) < 2:
        return {"share_net_p5": np.nan, "share_net_p50": np.nan, "share_net_p95": np.nan,
                "networks": len(share), "runs_per_network": len(frame) / max(len(share), 1)}
    return {"share_net_p5": share.quantile(0.05), "share_net_p50": share.quantile(0.5),
            "share_net_p95": share.quantile(0.95), "networks": len(share),
            "runs_per_network": len(frame) / len(share)}


def paired_wins(a: str, b: str, tail: float = 0.10) -> dict:
    """Share of the networks of the ensemble on which experiment ``a`` has the smaller loss than ``b``
    (same networks and hazard events per seed): mean loss and the mean of the worst ``tail`` of runs."""
    x, y = portfolio(a), portfolio(b)
    seeds = x.index.intersection(y.index)
    draw = network_draw(a).loc[seeds]
    frame = pd.DataFrame({"a": x.loss.loc[seeds], "b": y.loss.loc[seeds], "draw": draw})

    def worst(v):
        return v[v <= v.quantile(tail)].mean()

    by = frame.groupby("draw")
    mean_a, mean_b = by.a.mean(), by.b.mean()
    tail_a, tail_b = by.a.apply(worst), by.b.apply(worst)
    return {"wins_mean": float((mean_a > mean_b).mean()), "wins_tail": float((tail_a > tail_b).mean()),
            "gain_mean": float((mean_a - mean_b).mean()), "gain_tail": float((tail_a - tail_b).mean()),
            "networks": len(mean_a)}


# ----------------------------------------------------------------------------- who is adapted
def adapted_assets(strategy: str, number: int = 100, n_seeds: int = 50) -> pd.Series:
    """Share of runs in which each asset is protected by ``strategy`` (SSP5-8.5, observed network):
    the random strategy and the tie-breaking of the degree ranking depend on the seed."""
    import contextlib
    import io
    import warnings

    from prisk import experiment

    seeds = pd.read_csv(paths.RANDOM_SEEDS)["seed"].astype(int).tolist()[:n_seeds]
    counts = pd.Series(0.0, index=pd.Index([], name="asset_id"))
    for seed in seeds:
        params = experiment.Parameters(seed=seed, adaptation=strategy, number_to_adapt=number,
                                       climate_scenario="ssp585")
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, links, exposure = experiment.load_tables(params)
            exposure = experiment.apply_adaptation(exposure.copy(), links, params)
        chosen = exposure.loc[exposure.flood_protection >= 1e6, "asset_id"].drop_duplicates()
        counts = counts.add(pd.Series(1.0, index=chosen.values), fill_value=0.0)
    return counts / len(seeds)


def adapted_profile(strategy: str, number: int = 100) -> dict:
    """Who is protected: asset types, size, value, flood depth, degree, owners and states,
    averaged over runs (weights = share of runs in which an asset is protected)."""
    w = adapted_assets(strategy, number)
    a = assets().drop_duplicates("asset_id").set_index("asset_id").loc[w.index]
    depth = flood_depths()
    ssp = depth[depth.scenario.eq("ssp585")].drop_duplicates("asset_id").set_index("asset_id")
    n = w.sum()
    owner = a["owner"].fillna("")
    states = asset_states().reindex(w.index).fillna("Other")
    by_state = w.groupby(states).sum().sort_values(ascending=False)
    plants = a["type"].eq("power")
    return {
        "strategy": strategy, "assets": n,
        "plants": w[a.type.eq("power")].sum(), "mines": w[a.type.eq("mine")].sum(),
        "terminals": w[a.type.eq("terminal")].sum(),
        "plant_mw_mean": float((w[plants] * a.loc[plants, "production"]).sum() / w[plants].sum())
        if plants.any() else np.nan,
        "plant_mw_total": float((w[plants] * a.loc[plants, "production"]).sum()),
        "replacement_bn": float((w * a["replacement_value"]).sum() / 1e9),
        "depth_1000": float((w * ssp[1000].reindex(w.index).fillna(0)).sum() / n),
        "degree": float((w * a["degree"]).sum() / n),
        "coal_india": float(w[owner.str.contains("Coalfields|Coal India|Mahanadi", case=False)].sum()),
        "ntpc": float(w[owner.str.contains("NTPC", case=False)].sum()),
        "top_states": ", ".join(f"{s} {v:.0f}" for s, v in by_state.head(3).items()),
    }
