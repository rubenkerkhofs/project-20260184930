"""
Run the Monte Carlo experiments defined in config/experiments.yaml.

Every (experiment, seed) pair is one run of ``prisk.experiment.run`` (the code of
notebooks/10_monte_carlo_run.ipynb). Runs are executed in-process by a pool of
worker processes, each of which loads the inputs once. Results are written to
results/{asset,firm}_results/<experiment>/<seed>.parquet, with a manifest.json
that records the code, input data and parameters (``prisk.provenance``).

Seeds whose output already exists are skipped, so an interrupted job can be
restarted -- but only if the existing results have the same fingerprint (same
code, data and parameters). Stale results stop the run; ``--replace-stale``
moves them to results/stale/<experiment>-<time>/ and reruns the experiment.
Failures are written to results/logs/failures.csv instead of being skipped
silently.

Usage::

    python scripts/run_experiments.py                         # everything
    python scripts/run_experiments.py -e present_25_inventory_low_protection
    python scripts/run_experiments.py --n-seeds 2 --jobs 2    # quick smoke test
    python scripts/run_experiments.py --status                # which results are current/stale
    python scripts/run_experiments.py --verify-restamp 3      # accept results stale only by a code change
                                                              # if 3 rerun seeds reproduce them bit for bit
"""

import argparse
import contextlib
import csv
import io
import os
import shutil
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths, provenance  # noqa: E402

CONFIG = paths.ROOT / "config" / "experiments.yaml"
LOGS = paths.RESULTS / "logs"
MEMORY_PER_WORKER = 2 * 2**30  # measured peak ~1.3 GB per worker, with headroom


def default_jobs() -> int:
    """One worker per core, but no more than the memory allows."""
    cores = os.cpu_count() or 1
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return cores
    return max(1, min(cores, memory // MEMORY_PER_WORKER))


def load_seeds(n_seeds: int, master_seed: int) -> list:
    """Load the fixed list of seeds, or create it once from ``master_seed``."""
    legacy = paths.PROCESSED / "random_seeds.parquet"
    if not paths.RANDOM_SEEDS.exists() and legacy.exists():
        # Seed file of the original submission (single column named '0').
        pd.read_parquet(legacy).iloc[:, 0].rename("seed").to_csv(paths.RANDOM_SEEDS, index=False)
    if not paths.RANDOM_SEEDS.exists():
        rng = np.random.default_rng(master_seed)
        seeds = rng.choice(np.arange(1, 10_000_000), size=10_000, replace=False)
        pd.Series(seeds, name="seed").to_csv(paths.RANDOM_SEEDS, index=False)
        print(f"Created {paths.RANDOM_SEEDS.relative_to(paths.ROOT)} from master_seed={master_seed}")
    seeds = pd.read_csv(paths.RANDOM_SEEDS)["seed"].astype(int).tolist()
    if len(seeds) < n_seeds:
        raise ValueError(f"Only {len(seeds)} seeds available, {n_seeds} requested")
    return seeds[:n_seeds]


def prepare() -> None:
    """One-off work shared by all runs: wind fields of all cyclone tracks at the assets."""
    import geopandas as gpd

    from prisk import experiment
    from prisk.tropical_cyclone.tc import precompute_track_impacts

    with contextlib.redirect_stdout(io.StringIO()):
        assets, _, _ = experiment.build_network(experiment.Parameters())
    precompute_track_impacts(gpd.GeoDataFrame(
        assets, geometry=gpd.points_from_xy(assets.longitude, assets.latitude), crs="EPSG:4326"))


def _init_worker() -> None:
    warnings.filterwarnings("ignore")


def run_one(name: str, seed: int, parameters: dict) -> tuple:
    from prisk import experiment

    asset_file = paths.ASSET_RESULTS / name / f"{seed}.parquet"
    firm_file = paths.FIRM_RESULTS / name / f"{seed}.parquet"
    if asset_file.exists() and firm_file.exists():
        return name, seed, "skipped", "", 0.0
    start = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            asset_results, firm_results = experiment.run(
                experiment.Parameters(seed=int(seed), experiment_name=name, **parameters))
        for frame, path in [(asset_results, asset_file), (firm_results, firm_file)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
        return name, seed, "ok", "", time.time() - start
    except Exception:  # keep going, but record the failure
        return name, seed, "failed", traceback.format_exc(), time.time() - start


def verify_one(name: str, seed: int, parameters: dict) -> tuple:
    """Rerun one seed and compare it with the stored asset and firm results (bit for bit)."""
    from prisk import experiment

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            new = experiment.run(experiment.Parameters(seed=int(seed), experiment_name=name, **parameters))
        for frame, folder in zip(new, (paths.ASSET_RESULTS, paths.FIRM_RESULTS)):
            old = pd.read_parquet(folder / name / f"{seed}.parquet")
            if not old.reset_index(drop=True).equals(frame.reset_index(drop=True)[old.columns]):
                return name, seed, "different"
        return name, seed, "identical"
    except Exception:
        return name, seed, "failed: " + traceback.format_exc().strip().splitlines()[-1]


def verify_restamp(names: dict, n_check: int, jobs: int) -> int:
    """For experiments stale only because the code changed: rerun ``n_check`` stored seeds (first,
    middle, last); restamp the experiment if every rerun is identical, else leave it stale."""
    candidates = {n: p for n, p in names.items()
                  if provenance.status(n, p) == "stale" and provenance.code_only_change(n, p)}
    skipped = [n for n, p in names.items() if provenance.status(n, p) == "stale" and n not in candidates]
    for n in skipped:
        print(f"not eligible (parameters or data changed): {n}")
    checks = []
    for name, parameters in candidates.items():
        stored = sorted(int(f.stem) for f in (paths.ASSET_RESULTS / name).glob("*.parquet"))
        order = {s: i for i, s in enumerate(pd.read_csv(paths.RANDOM_SEEDS)["seed"].astype(int))}
        stored.sort(key=lambda s: order.get(s, len(order)))
        picks = [stored[i] for i in np.unique(np.linspace(0, len(stored) - 1, n_check).round().astype(int))]
        checks.extend((name, seed, parameters) for seed in picks)
    if not checks:
        print("Nothing to verify.")
        return 0
    print(f"Verifying {len(candidates)} experiments ({len(checks)} reruns) ...")
    prepare()
    outcome = {n: [] for n in candidates}
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker) as pool:
        for future in as_completed([pool.submit(verify_one, *c) for c in checks]):
            name, seed, result = future.result()
            outcome[name].append((seed, result))
    bad = 0
    for name, results in outcome.items():
        if all(r == "identical" for _, r in results):
            provenance.restamp(name, candidates[name], {
                "verified": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "seeds_rerun": [int(s) for s, _ in results], "result": "bit-identical"})
            print(f"restamped  {name} ({len(results)} seeds identical)")
        else:
            bad += 1
            print(f"STILL STALE {name}: " + ", ".join(f"{s}: {r}" for s, r in results))
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the PRISK Monte Carlo experiments.")
    parser.add_argument("-e", "--experiment", action="append", help="run only this experiment (repeatable)")
    parser.add_argument("--n-seeds", type=int, help="override n_seeds from the config")
    parser.add_argument("--jobs", type=int, default=default_jobs(),
                        help="number of worker processes (default: one per core, at most one per 2 GB of memory)")
    parser.add_argument("--replace-stale", action="store_true",
                        help="move results produced with other code/data/parameters to results/stale/ and rerun")
    parser.add_argument("--status", action="store_true", help="only report the state of every experiment")
    parser.add_argument("--verify-restamp", type=int, metavar="N",
                        help="for results stale only because the code changed: rerun N stored seeds and, if all "
                             "are bit-identical, accept the results under the current code")
    args = parser.parse_args()

    config = provenance.load_config(CONFIG)
    experiments = config["experiments"]
    selected = args.experiment or list(experiments)
    unknown = set(selected) - set(experiments)
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(sorted(unknown))}")

    runnable, stale = {}, []
    for name in selected:
        parameters = provenance.experiment_parameters(config, name)
        missing = [k for k, v in parameters.items() if v is None]
        if missing:
            print(f"Skipping {name}: parameter(s) {missing} not set in {CONFIG.name}")
            continue
        runnable[name] = parameters
        state = provenance.status(name, parameters)
        if args.status:
            n = len(list((paths.ASSET_RESULTS / name).glob("*.parquet"))) if state != "empty" else 0
            print(f"{state:8s} {n:5d} seeds  {name}")
        if state == "stale":
            stale.append(name)
    if args.status:
        return 0
    if args.verify_restamp:
        return verify_restamp(runnable, args.verify_restamp, args.jobs)
    if stale and not args.replace_stale:
        print("Results produced with other code, data or parameters than the current ones:")
        print("\n".join(f"  {name}" for name in stale))
        print("Rerun with --replace-stale to move them to results/stale/ and recompute them.")
        return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in stale:
        for directory in provenance.experiment_dirs(name):
            if directory.exists():
                target = paths.RESULTS / "stale" / directory.parent.name / f"{name}-{stamp}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(directory), str(target))
        print(f"Moved stale results of {name} to results/stale/")

    jobs = []
    for name, parameters in runnable.items():
        if provenance.status(name, parameters) != "current" or not provenance.read_manifest(name):
            provenance.write_manifest(name, parameters)
        for seed in load_seeds(args.n_seeds or config["seeds"][name], config["master_seed"]):
            jobs.append((name, seed, parameters))

    print(f"{len(jobs)} runs scheduled on {args.jobs} worker processes")
    print("Preparing cyclone wind fields (first time only) ...")
    prepare()
    LOGS.mkdir(parents=True, exist_ok=True)
    failures, start = [], time.time()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            name, seed, status, error, seconds = future.result()
            print(f"[{i}/{len(jobs)}] {name} seed={seed}: {status} ({seconds:.1f} s)")
            if status == "failed":
                failures.append({"experiment": name, "seed": seed, "error": error})
    print(f"Finished in {time.time() - start:.1f} s")

    if failures:
        with open(LOGS / "failures.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["experiment", "seed", "error"])
            writer.writeheader()
            writer.writerows(failures)
        print(f"{len(failures)} runs failed, see {(LOGS / 'failures.csv').relative_to(paths.ROOT)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
