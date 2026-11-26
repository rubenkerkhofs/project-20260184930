"""Consolidated results: one parquet file per experiment instead of one per seed.

The simulation writes one file per seed (results/asset_results/<name>/<seed>.parquet),
which keeps runs independent and restartable but makes reading 10,000 seeds x 69
experiments slow. This module keeps results/consolidated/<name>.parquet with the
columns the analysis needs (seed, asset and the loss components) and updates it
incrementally: only seed files not yet in it are read, in parallel. The file is
rebuilt from scratch when the experiment's provenance fingerprint changes.

Seed files written in the last few seconds are skipped (they may still be being
written) and picked up next time.

Usage::

    python -m analysis.store            # consolidate every experiment with results
    python -m analysis.store NAME ...   # only these
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from prisk import paths, provenance

CONSOLIDATED = paths.RESULTS / "consolidated"
COLUMNS = ["asset", "replacement_costs", "direct_disruptions", "upstream_shocks", "downstream_shocks",
           "business_disruption", "exposure"]
FIRM_COLUMNS = ["firm", "direct_damages", "direct_disruptions", "upstream_shocks", "downstream_shocks",
                "business_disruption", "exposure"]
SETTLE_SECONDS = 10
# kind -> (folder of the per-seed files, columns, key column, suffix of the consolidated file)
KINDS = {"asset": (paths.ASSET_RESULTS, COLUMNS, "asset", ""),
         "firm": (paths.FIRM_RESULTS, FIRM_COLUMNS, "firm", ".firms")}


def _read(path, columns) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=columns)
    frame.insert(0, "seed", int(path.stem))
    return frame


def _seed_files(name: str, folder) -> dict:
    now = time.time()
    out = {}
    for entry in os.scandir(folder / name):
        if entry.name.endswith(".parquet") and now - entry.stat().st_mtime > SETTLE_SECONDS:
            out[int(entry.name[:-8])] = folder / name / entry.name
    return out


def update(name: str, workers: int = 8, kind: str = "asset") -> pd.DataFrame:
    """Consolidated asset (or firm) results of ``name`` (seed, key, components), brought up to date."""
    folder, columns, key, suffix = KINDS[kind]
    CONSOLIDATED.mkdir(parents=True, exist_ok=True)
    target, meta_path = CONSOLIDATED / f"{name}{suffix}.parquet", CONSOLIDATED / f"{name}{suffix}.json"
    fingerprint = provenance.read_manifest(name).get("fingerprint")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    table = None
    if target.exists() and meta.get("fingerprint") == fingerprint:
        table = pd.read_parquet(target)
    files = _seed_files(name, folder)
    have = set() if table is None else set(table.seed.unique())
    new = [files[s] for s in sorted(set(files) - have)]
    if not new and table is not None:
        return table
    frames = []
    with ThreadPoolExecutor(workers) as pool:
        for path, frame in zip(new, pool.map(lambda f: _safe_read(f, columns), new)):
            if frame is not None:
                frames.append(frame)
    if table is not None:
        frames.insert(0, table)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["seed"] + columns)
    table[key] = table[key].astype("category")
    table = table.sort_values(["seed"], kind="stable").reset_index(drop=True)
    tmp = target.with_suffix(".tmp")
    table.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, target)
    meta_path.write_text(json.dumps({"fingerprint": fingerprint, "seeds": int(table.seed.nunique())}) + "\n")
    return table


def _safe_read(path, columns):
    try:
        return _read(path, columns)
    except Exception:  # file still being written: picked up next time
        return None


def main(names) -> None:
    names = names or sorted(p.name for p in paths.ASSET_RESULTS.iterdir()
                            if p.is_dir() and provenance.has_results(p.name))
    for name in names:
        start = time.time()
        table = update(name)
        print(f"{name}: {table.seed.nunique()} seeds ({time.time() - start:.1f} s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
