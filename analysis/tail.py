"""Does the supply chain drive the tail? Diagnostics of the network effect.

Per Monte Carlo run, the supply-chain loss is loss(linked) - loss(isolated) on
the same hazard events (analysis.data.network_effect). This module asks

  1. how heavy-tailed the supply-chain loss is compared with the direct loss,
  2. whether the worst runs overall are also the worst supply-chain runs,
  3. which assets carry the supply-chain loss in its worst runs, and
  4. whether the critical nodes (high-degree suppliers) are exposed to floods.

Usage::

    python -m analysis.tail [experiment] [isolated]
"""

import sys

import pandas as pd

from analysis import data, store
from analysis.tables import ISO, main_name


def asset_losses(name: str) -> pd.DataFrame:
    """Loss (USD, positive) per seed and supply-chain asset."""
    members = set(data.assets().loc[data.assets().in_supply_chain, "name"])
    f = store.update(name)
    f = f[f.asset.astype(str).isin(members)].assign(loss=lambda x: x.replacement_costs + x.business_disruption)
    out = f.pivot_table(index="seed", columns="asset", values="loss", aggfunc="sum", observed=True)
    out.columns = out.columns.astype(str)
    return out  # seeds x assets


def runs(name: str, isolated: str) -> pd.DataFrame:
    """Per seed, in % of portfolio value (positive = loss): total, direct (isolated), supply chain."""
    linked, iso = data.portfolio(name), data.portfolio(isolated)
    seeds = linked.index.intersection(iso.index)
    out = pd.DataFrame({"total": -linked.loss.loc[seeds], "direct": -iso.loss.loc[seeds]})
    out["supply_chain"] = out.total - out.direct
    return out


def tail_ratio(x: pd.Series, q: float = 0.95) -> float:
    """Mean of the worst (1 - q) of runs relative to the mean (1 = no tail)."""
    return x[x >= x.quantile(q)].mean() / x.mean()


def by_quantile(r: pd.DataFrame, bins=(0, 50, 75, 90, 95, 99, 100)) -> pd.DataFrame:
    """Supply-chain share of the loss by percentile bin of the total loss (worst runs last)."""
    pct = r.total.rank(pct=True) * 100
    cut = pd.cut(pct, bins=list(bins), include_lowest=True)
    g = r.groupby(cut, observed=True)
    return pd.DataFrame({"runs": g.size(), "total": g.total.mean(), "supply_chain": g.supply_chain.mean(),
                         "share": g.supply_chain.mean() / g.total.mean()})


def critical_nodes(top: int = 15) -> pd.DataFrame:
    """Suppliers by number of clients, with their flood exposure (present-day depths)."""
    a = data.assets().set_index("asset_id")
    links = data.supply_chain_links().drop_duplicates(["client", "supplier"])
    clients = links.groupby("supplier").client.nunique()
    depths = data.flood_depths()
    depths = depths[depths.scenario == "present"].set_index("asset_id") if "scenario" in depths else depths.set_index("asset_id")
    out = pd.DataFrame({"name": a.name.reindex(clients.index), "type": a.type.reindex(clients.index),
                        "clients": clients, "capacity": a.production.reindex(clients.index),
                        "depth_100": depths[100].reindex(clients.index), "depth_1000": depths[1000].reindex(clients.index)})
    return out.sort_values("clients", ascending=False).head(top)


def exposure_by_degree() -> pd.DataFrame:
    """Share of suppliers with any 1000-year / 100-year flood depth, by number of clients."""
    links = data.supply_chain_links().drop_duplicates(["client", "supplier"])
    clients = links.groupby("supplier").client.nunique()
    depths = data.flood_depths()
    depths = depths[depths.scenario == "present"].set_index("asset_id") if "scenario" in depths else depths.set_index("asset_id")
    t = pd.DataFrame({"clients": clients, "d100": depths[100].reindex(clients.index) > 0,
                      "d1000": depths[1000].reindex(clients.index) > 0})
    t["degree"] = pd.cut(t.clients, [0, 1, 3, 10, 1000], labels=["1", "2-3", "4-10", ">10"])
    g = t.groupby("degree", observed=True)
    return pd.DataFrame({"suppliers": g.size(), "flooded_1000yr": g.d1000.mean(), "flooded_100yr": g.d100.mean()})


def carriers(name: str, isolated: str, q: float = 0.95, top: int = 10) -> pd.DataFrame:
    """Assets carrying the supply-chain loss in the worst supply-chain runs (USD million per run)."""
    linked, iso = asset_losses(name), asset_losses(isolated)
    seeds = linked.index.intersection(iso.index)
    effect = linked.loc[seeds] - iso.loc[seeds]
    total = effect.sum(axis=1)
    worst = total >= total.quantile(q)
    a = data.assets().drop_duplicates("name").set_index("name")
    out = pd.DataFrame({"worst_runs": effect[worst].mean() / 1e6, "all_runs": effect.mean() / 1e6})
    out["type"] = a.type.reindex(out.index)
    out["degree"] = a.degree.reindex(out.index)
    return out.sort_values("worst_runs", ascending=False).head(top)


def report(name: str = main_name("ssp585", 5), isolated: str = ISO) -> None:
    r = runs(name, isolated)
    print(f"== {name} ({len(r)} runs; % of portfolio value)")
    print(f"means: total {r.total.mean():.2f}, direct {r.direct.mean():.2f}, supply chain {r.supply_chain.mean():.2f}")
    print(f"tail ratio (mean of worst 5% / mean): total {tail_ratio(r.total):.2f}, direct {tail_ratio(r.direct):.2f}, "
          f"supply chain {tail_ratio(r.supply_chain):.2f}")
    print(f"rank correlation direct vs supply chain: {r.direct.corr(r.supply_chain, method='spearman'):.2f}")
    worst_total = set(r.index[r.total >= r.total.quantile(0.95)])
    worst_sc = set(r.index[r.supply_chain >= r.supply_chain.quantile(0.95)])
    print(f"overlap of the worst 5% total and worst 5% supply-chain runs: {len(worst_total & worst_sc)} of {len(worst_sc)}")
    print("\nby percentile of the total loss:")
    print(by_quantile(r).round(3).to_string())
    print("\nsuppliers: flood exposure by number of clients")
    print(exposure_by_degree().round(2).to_string())
    print("\ncritical nodes")
    print(critical_nodes().round(2).to_string())
    print("\nassets carrying the supply-chain loss in its worst 5% of runs (USD million per run)")
    print(carriers(name, isolated).round(1).to_string())


if __name__ == "__main__":
    report(*sys.argv[1:])
