"""
Provenance of experiment results.

Every experiment directory (results/{asset,firm}_results/<experiment>/) holds a
``manifest.json`` that records what its results were produced with: the
parameters, a hash of the model code (src/prisk), a hash of every input file,
the git commit and the package versions. Their combination is the experiment's
*fingerprint*. ``scripts/run_experiments.py`` only reuses existing seed files
when the fingerprint is unchanged, and ``check`` lets analysis code verify that
results are current before using them.
"""

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Dict, List

from prisk import paths

MANIFEST = "manifest.json"
PACKAGES = ["numpy", "pandas", "numba", "scipy", "geopandas", "climada"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_tree(files: List[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(_sha256_file(path).encode())
    return digest.hexdigest()


@lru_cache(maxsize=None)
def code_hash() -> str:
    """Hash of every Python source file of the model (src/prisk)."""
    package = Path(__file__).resolve().parent
    return _sha256_tree(list(package.rglob("*.py")), package)


def input_files(tc_coupling: str = "alpha_params_tc.xlsx") -> List[Path]:
    """Input files that determine the results of an experiment."""
    files = [
        paths.SUPPLY_CHAIN_WORKBOOK,
        paths.FLOOD_DEPTHS,  # every climate scenario
        paths.FLOOD_DEPTH_STATISTICS,  # every depth statistic (Parameters.flood_depth_statistic)
        paths.PROCESSED / "coastal_depths" / "coastal_depth_statistics.parquet",  # coastal floods (prisk.coastal)
        paths.DAMAGE_CURVES,
        paths.PROCESSED / tc_coupling,
        paths.DISCHARGE_TIMESERIES,
        paths.HYDROBASINS,
        paths.BASIN_OUTLETS,
        paths.TC_CATALOGUE,
        paths.TC_ANNUAL_RATES,
        paths.TC_MANIFEST,  # identifies the track files (release, seed, number of tracks)
        paths.RAIL_ROUTES,  # scripts/build_rail_network.py (used when rail_network is on)
        paths.COAL_MONTHLY,  # seasonality (prisk.seasonality)
        paths.PLANT_STOCK_OFFSETS,  # plant stocks (prisk.plant_stocks)
        paths.PLANT_STOCK_TARGETS,
        paths.PLANT_RAIL_LAG,  # rail congestion (Parameters.rail_congestion)
    ]
    return list(dict.fromkeys(files))


@lru_cache(maxsize=None)
def _file_hash(path: Path) -> str:
    return _sha256_file(paths.require(path))


def data_hashes(tc_coupling: str = "alpha_params_tc.xlsx") -> Dict[str, str]:
    return {str(p.relative_to(paths.ROOT)): _file_hash(p) for p in input_files(tc_coupling)}


def _data(parameters: dict) -> Dict[str, str]:
    out = data_hashes(parameters.get("tc_coupling", "alpha_params_tc.xlsx"))
    strategy = parameters.get("adaptation", "None")
    if strategy in ("own_loss", "systemic_loss"):  # trained protection rankings (section 41)
        ranking = paths.protection_ranking(parameters.get("climate_scenario", "present"), strategy)
        out[str(ranking.relative_to(paths.ROOT))] = _file_hash(ranking)
    return out


def fingerprint(parameters: dict) -> str:
    """Identifies the results of an experiment: parameters, model code, input data."""
    content = {
        "parameters": parameters,
        "code": code_hash(),
        "data": _data(parameters),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def manifest(parameters: dict) -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return {
        "fingerprint": fingerprint(parameters),
        "parameters": parameters,
        "code_hash": code_hash(),
        "data": _data(parameters),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "config", "data/processed")),
        "python": platform.python_version(),
        "packages": versions,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def experiment_dirs(name: str) -> List[Path]:
    return [paths.ASSET_RESULTS / name, paths.FIRM_RESULTS / name]


def read_manifest(name: str) -> dict:
    path = paths.ASSET_RESULTS / name / MANIFEST
    return json.loads(path.read_text()) if path.exists() else {}


def write_manifest(name: str, parameters: dict) -> None:
    content = json.dumps(manifest(parameters), indent=2, sort_keys=True, default=str)
    for directory in experiment_dirs(name):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / MANIFEST).write_text(content + "\n")


def has_results(name: str) -> bool:
    return any(any(d.glob("*.parquet")) for d in experiment_dirs(name) if d.exists())


def status(name: str, parameters: dict) -> str:
    """'empty' (no results), 'current' (same fingerprint), or 'stale'."""
    if not has_results(name):
        return "empty"
    return "current" if read_manifest(name).get("fingerprint") == fingerprint(parameters) else "stale"


def check(name: str) -> dict:
    """Raise if the results of ``name`` were produced with other code, data or
    parameters than the current ones; return the manifest otherwise."""
    config = load_config()
    if name not in config["experiments"]:
        raise KeyError(f"{name} is not in config/experiments.yaml")
    parameters = experiment_parameters(config, name)
    state = status(name, parameters)
    if state != "current":
        raise RuntimeError(f"results of {name} are {state}: rerun `make simulate` "
                           f"(or scripts/run_experiments.py -e {name})")
    return read_manifest(name)


TWIN_SEPARATOR = "__"


def load_config(path: Path = None) -> dict:
    """config/experiments.yaml with the conclusion checks expanded: for every variant listed under
    ``conclusion_checks.variants``, one experiment ``<variant>__<twin>`` per twin (the variant's
    parameters with the twin's overrides on top), run with ``conclusion_checks.n_seeds`` seeds
    (``config["seeds"][name]``; other experiments use ``n_seeds``)."""
    import yaml

    config = yaml.safe_load((path or paths.ROOT / "config" / "experiments.yaml").read_text())
    experiments = config["experiments"]
    seeds = {name: config["n_seeds"] for name in experiments}
    checks = config.get("conclusion_checks") or {}
    twins = checks.get("twins", {})
    for variant, which in (checks.get("variants") or {}).items():
        if variant not in experiments:
            raise KeyError(f"conclusion check of unknown experiment {variant!r}")
        for twin in (twins if which in (None, "all") else which):
            name = f"{variant}{TWIN_SEPARATOR}{twin}"
            experiments[name] = {**(experiments[variant] or {}), **twins[twin]}
            seeds[name] = checks.get("n_seeds", config["n_seeds"])
    config["seeds"] = seeds
    return config


def experiment_parameters(config: dict, name: str) -> dict:
    """Parameters of experiment ``name``: model constants, defaults, overrides."""
    return {**config.get("model", {}), **config["defaults"], **(config["experiments"][name] or {})}


def code_only_change(name: str, parameters: dict) -> bool:
    """True if the results of ``name`` are stale only because the model code changed (same
    parameters and input data as recorded in their manifest)."""
    old = read_manifest(name)
    return (bool(old) and old.get("parameters") == json.loads(json.dumps(parameters, default=str))
            and old.get("data") == _data(parameters) and old.get("code_hash") != code_hash())


def restamp(name: str, parameters: dict, verification: dict) -> None:
    """Accept existing results under the current code after a verification rerun reproduced them
    bit for bit (scripts/run_experiments.py --verify-restamp). The manifest gets the current
    fingerprint and keeps the earlier provenance and the verification record."""
    old = read_manifest(name)
    new = manifest(parameters)
    new["restamped"] = {**verification,
                        "previous_code_hash": old.get("code_hash"),
                        "previous_git_commit": old.get("git_commit"),
                        "results_created": old.get("results_created", old.get("created"))}
    new["results_created"] = new["restamped"]["results_created"]
    content = json.dumps(new, indent=2, sort_keys=True, default=str)
    for directory in experiment_dirs(name):
        if directory.exists():
            (directory / MANIFEST).write_text(content + "\n")
