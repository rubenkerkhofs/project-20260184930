"""Checks of the supply-chain attribution of the losses.

The model labels every day of lost output of an asset as a direct disruption
(own capacity constrained), an upstream shock (input shortage) or a downstream
shock (a client is disrupted). This script tests the labels against a
counterfactual: the same hazard events with the supply-chain links removed
(``supply_chain_links=False``), so that every asset only suffers its own shocks.
If the labels are right,

    loss(linked) - loss(isolated)  ==  supply-chain label of the linked run

and the direct label of the linked run equals the loss of the isolated run.
A run without hazards checks that the network is in equilibrium (all zero).

Writes results/diagnostics/supply_chain/<scenario>.parquet (one row per seed
and variant, losses per component in USD and in % of the portfolio value) and
prints a summary.

Usage::

    python scripts/diagnose_supply_chain.py --n-seeds 200 --scenario present --scenario ssp585
    python scripts/diagnose_supply_chain.py --set capacity_headroom=1.0 --label no_catch_up
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prisk import paths  # noqa: E402

OUT = paths.RESULTS / "diagnostics" / "supply_chain"
COLUMNS = ["replacement_costs", "direct_disruptions", "upstream_shocks", "downstream_shocks",
           "business_disruption", "exposure"]


def members() -> set:
    book = pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name=None)
    links = book["supply chain"]
    ids = set(links.client) | set(links.supplier)
    assets = book["assets"]
    return set(assets.loc[assets.asset_id.isin(ids), "name"])


def no_hazards(params):
    """Linked network, no hazard events."""
    from prisk import experiment
    from prisk.kernel import Kernel

    assets, objects, _ = experiment.build_network(params)
    kernel = Kernel(assets=objects, insurers=[])
    kernel.run(time_horizon=int(params.time_horizon * 365), seed=params.seed)
    return pd.DataFrame([{"asset": a.name, "replacement_costs": a.total_replacement_costs,
                          "business_disruption": a.total_business_disruption,
                          "upstream_shocks": a.total_upstream_shocks,
                          "downstream_shocks": a.total_downstream_shocks,
                          "direct_disruptions": a.total_direct_disruptions,
                          "exposure": a.base_value} for a in objects])


def one(task):
    from prisk import experiment

    seed, scenario, variant, chain, overrides = task
    params = experiment.Parameters(seed=int(seed), climate_scenario=scenario,
                                   supply_chain_links=(variant != "isolated"), **overrides)
    frame = no_hazards(params) if variant == "no_hazards" else experiment.run(params)[0]
    frame = frame[frame.asset.isin(chain)]
    totals = frame[COLUMNS].sum()
    return {"seed": int(seed), "scenario": scenario, "variant": variant, **totals.to_dict()}


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Per seed: loss components in % of portfolio value (positive = loss)."""
    t = table.copy()
    scale = 100 / t.exposure
    t["loss"] = (t.replacement_costs + t.business_disruption) * scale
    t["direct"] = (t.replacement_costs + t.direct_disruptions) * scale
    t["upstream"] = t.upstream_shocks * scale
    t["downstream"] = t.downstream_shocks * scale
    t["supply_chain"] = t.upstream + t.downstream
    wide = t.pivot(index="seed", columns="variant", values=["loss", "direct", "supply_chain", "upstream", "downstream"])
    out = pd.DataFrame({
        "loss_linked": wide["loss"]["linked"], "loss_isolated": wide["loss"]["isolated"],
        "label_direct": wide["direct"]["linked"], "label_supply_chain": wide["supply_chain"]["linked"],
        "label_upstream": wide["upstream"]["linked"], "label_downstream": wide["downstream"]["linked"],
    })
    out["network_effect"] = out.loss_linked - out.loss_isolated
    bd = (t.business_disruption * scale).groupby([t.seed, t.variant]).sum().unstack()["linked"]
    out["label_business_disruption"] = bd
    if "no_hazards" in wide["loss"]:
        out["loss_no_hazards"] = wide["loss"]["no_hazards"]
    return out


def report(name: str, s: pd.DataFrame) -> None:
    q = s.loss_linked.quantile(0.95)
    tail = s[s.loss_linked >= q]
    print(f"\n== {name}: {len(s)} seeds (losses in % of portfolio value, positive = loss)")
    for label, part in [("all runs", s), ("worst 5%", tail)]:
        m = part.mean()
        print(f"  {label:9s} linked {m.loss_linked:6.3f}  isolated {m.loss_isolated:6.3f}  "
              f"network effect {m.network_effect:6.3f}  |  labels: direct {m.label_direct:6.3f}  "
              f"supply chain {m.label_supply_chain:6.3f} (up {m.label_upstream:6.3f}, down {m.label_downstream:6.3f})")
    print(f"  supply-chain share: of total {m_all(s, 'label_supply_chain', 'loss_linked'):.0%} "
          f"(worst 5% {m_all(tail, 'label_supply_chain', 'loss_linked'):.0%}), "
          f"of business disruption {m_all(s, 'label_supply_chain', 'label_business_disruption'):.0%}; "
          f"network effect / total {m_all(s, 'network_effect', 'loss_linked'):.0%} "
          f"(worst 5% {m_all(tail, 'network_effect', 'loss_linked'):.0%})")
    corr = np.corrcoef(s.network_effect, s.label_supply_chain)[0, 1]
    print(f"  corr(network effect, supply-chain label) = {corr:.2f}")
    if "loss_no_hazards" in s:
        print(f"  no hazards: max |loss| = {s.loss_no_hazards.abs().max():.2e}")


def m_all(frame, num, den) -> float:
    return frame[num].mean() / frame[den].mean()


def parse_overrides(items) -> dict:
    """key=value pairs for prisk.experiment.Parameters (numbers and booleans parsed)."""
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        if value in ("True", "False"):
            value = value == "True"
        out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override a model parameter (repeatable), e.g. --set capacity_headroom=1.0")
    parser.add_argument("--label", default="", help="suffix of the output files")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    scenarios = args.scenario or ["present", "ssp585"]
    seeds = pd.read_csv(paths.RANDOM_SEEDS)["seed"].astype(int).tolist()[: args.n_seeds]
    chain = members()
    overrides = parse_overrides(args.set)
    suffix = f"_{args.label}" if args.label else ""
    OUT.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        tasks = [(s, scenario, v, chain, overrides) for s in seeds for v in ("linked", "isolated")]
        tasks += [(s, scenario, "no_hazards", chain, overrides) for s in seeds[:5]]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(one, tasks, chunksize=4))
        table = pd.DataFrame(rows)
        table.to_parquet(OUT / f"{scenario}{suffix}.parquet")
        s = summarise(table)
        s.to_csv(OUT / f"{scenario}{suffix}_summary.csv")
        report(f"{scenario}{suffix} {overrides}", s)


if __name__ == "__main__":
    main()
