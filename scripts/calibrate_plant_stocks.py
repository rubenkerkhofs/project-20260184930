"""
Calibrate the plants' seasonal coal stock targets to the CEA observations
(REVISION_NOTES.md section 28; prisk.plant_stocks).

The model draws plant stocks down by itself when mine output and dispatch are
capped in the monsoon, so the observed stock levels cannot serve as targets
directly. Starting from the observed monthly medians (pithead and other plants),
the targets are updated multiplicatively,

    target_m <- target_m * observed_m / simulated_m,

where simulated_m is the median over plants of their mean stock in month m
(days of normal burn) in Monte Carlo runs under present-day hazards (medium
protection, as the coal-flow calibration). Targets are kept between 3 and 90
days.

Writes data/processed/plant_stocks/targets.csv (month, group, target_days) and
calibration.csv (observed and simulated medians per iteration).

Usage::

    python scripts/calibrate_plant_stocks.py                 # 3 iterations x 40 runs
    python scripts/calibrate_plant_stocks.py --iterations 4 --runs 60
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths, plant_stocks  # noqa: E402

YEARS, PROTECTION, START_UP = 3, 25, 60
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_OF_DAY = np.repeat(np.arange(1, 13), MONTH_DAYS)


def one_run(seed: int) -> pd.DataFrame:
    """Median over plants of their mean stock (days of normal burn) per group and month."""
    from prisk import experiment
    from prisk.asset import PowerPlant

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = experiment.Parameters(seed=seed, time_horizon=YEARS, flood_protection=PROTECTION)
        assets, objs, firms = experiment.build_network(params)
        experiment.simulate(params, assets, objs, firms)
    ids = dict(zip(map(id, objs), assets["asset_id"]))
    plants = [a for a in objs if isinstance(a, PowerPlant) and a.recipe]
    pithead = plant_stocks.pithead_plants()
    burn = np.array([sum(a.recipe.values()) * a.capacity.current for a in plants])
    days = np.array([a.input_stock_history for a in plants]).T / burn  # day x plant
    day = np.arange(days.shape[0])
    keep = day >= START_UP
    month = MONTH_OF_DAY[day[keep] % 365]
    frame = pd.DataFrame(days[keep], columns=[ids[id(a)] for a in plants]).assign(month=month)
    per_plant = frame.groupby("month").mean().T  # plant x month
    per_plant["group"] = ["pithead" if p in pithead else "other" for p in per_plant.index]
    return per_plant.groupby("group").median().T.assign(seed=seed)  # month x group


def simulate(runs: int, workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(min(workers, runs)) as pool:
        frames = list(pool.map(one_run, range(1, runs + 1)))
    return pd.concat(frames).groupby(level=0)[list(plant_stocks.GROUPS)].median()


def write(targets: pd.DataFrame) -> None:
    long = targets.rename_axis("month").reset_index().melt(id_vars="month", var_name="group",
                                                            value_name="target_days")
    long.to_csv(paths.PLANT_STOCK_TARGETS, index=False)
    plant_stocks.targets.cache_clear()


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the plants' stock targets to CEA observations.")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    observed = plant_stocks.observed()
    targets = observed.copy()
    log = []
    for it in range(args.iterations + 1):
        write(targets)  # workers read the targets file
        simulated = simulate(args.runs, args.workers)
        error = (simulated / observed - 1).abs()
        print(f"iteration {it}: mean |simulated/observed - 1| = {error.mean().mean():.3f} "
              f"(max {error.max().max():.3f})", flush=True)
        for g in plant_stocks.GROUPS:
            for m in range(1, 13):
                log.append({"iteration": it, "group": g, "month": m, "observed": observed.loc[m, g],
                            "simulated": simulated.loc[m, g], "target": targets.loc[m, g]})
        if it == args.iterations:
            break
        targets = (targets * observed / simulated).clip(3, 90)
    pd.DataFrame(log).to_csv(paths.PLANT_STOCKS / "calibration.csv", index=False)
    # keep the targets of the best iteration
    best = pd.DataFrame(log).assign(err=lambda t: (t.simulated / t.observed - 1).abs())
    best_it = best.groupby("iteration").err.mean().idxmin()
    final = best[best.iteration == best_it].pivot(index="month", columns="group", values="target")
    write(final[list(plant_stocks.GROUPS)])
    print(f"Wrote {paths.PLANT_STOCK_TARGETS.relative_to(paths.ROOT)} (iteration {best_it})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
