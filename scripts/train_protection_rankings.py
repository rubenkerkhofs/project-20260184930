"""
Train the protection rankings of the strategies ``own_loss`` and ``systemic_loss`` (REVISION_NOTES.md
section 41) on the base model, for SSP5-8.5 and the present climate (low protection, observed stocks).

* own_loss: every flood-exposed asset's expected own loss (capital damage plus business disruption, USD)
  in the network without supply-chain links (an asset-by-asset risk assessment);
* systemic_loss: the reduction of the portfolio loss (percent of value, spillovers included) when only
  this asset is protected, from one run per asset and training seed (ablation).

Training seeds are drawn from their own stream and never coincide with the evaluation seeds
(data/processed/random_seeds.csv), so the strategies are evaluated out of sample.

Writes data/processed/protection_rankings/<scenario>_{own_loss,systemic_loss}.csv (asset_id, score,
sem, n_seeds; highest score protected first) and <scenario>_training.parquet (every training run).

Usage::

    python scripts/train_protection_rankings.py                  # both scenarios, 100 training seeds
    python scripts/train_protection_rankings.py --seeds 20 --scenario ssp585
"""

import argparse
import contextlib
import io
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from prisk import paths  # noqa: E402

BASE = {"ssp585": "ssp585_25_inventory_low_protection", "present": "present_25_inventory_low_protection"}
SEED_STREAM = (20260184930, 41)
_lookup = None


def training_seeds(n: int) -> list:
    """``n`` seeds from their own stream, none of them an evaluation seed."""
    used = set(pd.read_csv(paths.PROCESSED / "random_seeds.csv").seed)
    rng = np.random.default_rng(list(SEED_STREAM))
    out = []
    while len(out) < n:
        s = int(rng.integers(1, 2**31 - 1))
        if s not in used and s not in out:
            out.append(s)
    return out


def parameters(scenario: str, **overrides) -> dict:
    from prisk import provenance
    return {**provenance.experiment_parameters(provenance.load_config(), BASE[scenario]), **overrides}


def eligible(scenario: str) -> list:
    """Assets the strategies can protect: a positive 1000-year river or coastal depth."""
    from prisk import experiment
    with contextlib.redirect_stdout(io.StringIO()):
        *_, exposure = experiment.load_tables(experiment.Parameters(seed=1, **parameters(scenario)))
    depth = np.maximum(exposure[1000], exposure["coastal_1000"])
    return sorted(set(exposure.loc[depth > 0, "asset_id"]))


def one(task) -> tuple:
    scenario, label, overrides, seed = task
    global _lookup
    from prisk import experiment
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame, _ = experiment.run(experiment.Parameters(seed=int(seed), experiment_name=label,
                                                        **parameters(scenario, **overrides)))
    if _lookup is None:
        from analysis import data
        a = data.assets()
        _lookup = (a.drop_duplicates("name").set_index("name").asset_id, set(a.loc[a.in_supply_chain, "asset_id"]))
    ids, members = _lookup
    frame = frame.assign(asset_id=frame.asset.astype(str).map(ids))
    frame = frame[frame.asset_id.isin(members)]
    loss = frame.replacement_costs + frame.business_disruption  # USD, positive = loss
    row = {"scenario": scenario, "label": label, "seed": int(seed), "loss": 100 * loss.sum() / frame.exposure.sum()}
    own = None
    if label == "isolated":
        own = pd.DataFrame({"asset_id": frame.asset_id, "loss": loss}).groupby("asset_id").loss.sum()
    return row, own


def train(scenario: str, n_seeds: int, workers: int) -> None:
    seeds = training_seeds(n_seeds)
    assets = eligible(scenario)
    tasks = [(scenario, "base", {}, s) for s in seeds]
    tasks += [(scenario, "isolated", {"supply_chain_links": False}, s) for s in seeds]
    tasks += [(scenario, f"asset:{a}", {"adaptation": f"asset:{a}", "number_to_adapt": 1}, s)
              for a in assets for s in seeds]
    print(f"{scenario}: {len(assets)} eligible assets x {n_seeds} seeds -> {len(tasks)} runs", flush=True)
    rows, own = [], []
    with ProcessPoolExecutor(workers) as pool:
        for k, (row, o) in enumerate(pool.map(one, tasks, chunksize=4)):
            rows.append(row)
            if o is not None:
                own.append(o.rename(row["seed"]))
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(tasks)}", flush=True)
    runs = pd.DataFrame(rows)
    paths.PROTECTION_RANKINGS.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(paths.PROTECTION_RANKINGS / f"{scenario}_training.parquet", index=False)

    base = runs[runs.label == "base"].set_index("seed").loss
    ablation = runs[runs.label.str.startswith("asset:")].copy()
    ablation["asset_id"] = ablation.label.str.split(":", n=1).str[1]
    ablation["gain"] = ablation.seed.map(base) - ablation.loss  # percentage points of portfolio value avoided
    systemic = ablation.groupby("asset_id").gain.agg(["mean", "sem", "count"])
    systemic = systemic.reindex(assets).fillna({"mean": 0.0, "sem": 0.0, "count": 0})
    pd.DataFrame({"asset_id": systemic.index, "score": systemic["mean"].values, "sem": systemic["sem"].values,
                  "n_seeds": systemic["count"].astype(int).values}).sort_values(
        "score", ascending=False, kind="stable").to_csv(paths.protection_ranking(scenario, "systemic_loss"),
                                                        index=False)
    own = pd.concat(own, axis=1).reindex(assets).fillna(0.0)  # asset x seed, USD
    pd.DataFrame({"asset_id": own.index, "score": own.mean(axis=1).values,
                  "sem": (own.std(axis=1) / np.sqrt(own.shape[1])).values, "n_seeds": own.shape[1]}).sort_values(
        "score", ascending=False, kind="stable").to_csv(paths.protection_ranking(scenario, "own_loss"), index=False)
    print(f"  wrote {paths.protection_ranking(scenario, 'own_loss').name}, "
          f"{paths.protection_ranking(scenario, 'systemic_loss').name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=list(BASE), action="append")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    for scenario in args.scenario or list(BASE):
        train(scenario, args.seeds, args.workers)


if __name__ == "__main__":
    main()
