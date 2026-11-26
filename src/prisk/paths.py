"""
Central definition of all file locations used in the project.

Every notebook and module resolves its inputs and outputs through this file,
so the code no longer depends on the current working directory or on
hard-coded S3 URLs.

Layout (relative to the repository root)::

    data/raw/        source data, as obtained from the original provider (versioned)
    data/external/   large source data fetched by ``scripts/download_data.py`` (not versioned)
    data/processed/  data derived by code in this repository (versioned)
    results/         simulation output, tables and figures (not versioned)

Set the environment variable ``PRISK_ROOT`` to use a different root directory
(e.g. ``/data`` on Code Ocean, or a mounted Zenodo archive).
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("PRISK_ROOT", Path(__file__).resolve().parents[2]))

DATA = ROOT / "data"
RAW = DATA / "raw"
EXTERNAL = DATA / "external"
PROCESSED = DATA / "processed"

RESULTS = ROOT / "results"
ASSET_RESULTS = RESULTS / "asset_results"
FIRM_RESULTS = RESULTS / "firm_results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# --- raw inputs (versioned) -------------------------------------------------
DAMAGE_CURVES = RAW / "damage_curves.xlsx"
HYDROBASINS = RAW / "hydrobasins" / "hybas_as_lev06_v1c.shp"
BASIN_OUTLETS = RAW / "hydrobasins" / "HA_L6_outlets_India_constrained.csv"
COAL_MONTHLY = RAW / "seasonality" / "coal_monthly.csv"  # Ministry of Coal, see its README

# --- external inputs (downloaded, see scripts/download_data.py) -------------
DISCHARGE_TIMESERIES = EXTERNAL / "india_basins_timeseries.csv"
RAIL_ROUTES = PROCESSED / "rail" / "routes.parquet"  # scripts/build_rail_network.py
# Coal stocks at power plants (CEA daily coal stock reports; scripts/build_plant_stocks.py) and the
# calibrated stock targets (scripts/calibrate_plant_stocks.py)
PLANT_STOCKS = PROCESSED / "plant_stocks"
PLANT_STOCK_MONTHLY = PLANT_STOCKS / "monthly.csv"
PLANT_STOCK_OFFSETS = PLANT_STOCKS / "station_offsets.csv"
PLANT_STOCK_TARGETS = PLANT_STOCKS / "targets.csv"
PLANT_RAIL_LAG = PLANT_STOCKS / "rail_lag.csv"
# Protection rankings trained on the base model (scripts/train_protection_rankings.py; section 41):
# <climate scenario>_<strategy>.csv with asset_id, score (highest first)
PROTECTION_RANKINGS = PROCESSED / "protection_rankings"


def protection_ranking(scenario: str, strategy: str):
    return PROTECTION_RANKINGS / f"{scenario}_{strategy}.csv"
TC_TRACK_DIR = EXTERNAL / "tc_tracks"  # rebuilt by scripts/build_tc_event_set.py

# --- processed inputs (produced by this repository) -------------------------
ALPHA_PARAMS_TC = PROCESSED / "alpha_params_tc.xlsx"
SUPPLY_CHAINS = PROCESSED / "supply_chains"
# Network (assets, firms, ownership, supply chain). Its "flood exposure" sheet is
# superseded by FLOOD_DEPTHS, which covers every climate scenario.
SUPPLY_CHAIN_WORKBOOK = SUPPLY_CHAINS / "supply-chain-present.xlsx"
FLOOD_DEPTHS = PROCESSED / "flood_depths" / "flood_depths.csv"  # scripts/extract_flood_depths.py
# every depth statistic (long format; the model reads Parameters.flood_depth_statistic from it)
FLOOD_DEPTH_STATISTICS = PROCESSED / "flood_depths" / "flood_depth_statistics.parquet"
RANDOM_SEEDS = PROCESSED / "random_seeds.csv"
TC_EVENT_SET = PROCESSED / "tc_event_set"  # built by scripts/build_tc_event_set.py
TC_CATALOGUE = TC_EVENT_SET / "catalogue.parquet"
TC_ANNUAL_RATES = TC_EVENT_SET / "annual_rates.csv"
TC_MANIFEST = TC_EVENT_SET / "manifest.json"


def tc_track_file(sid: str) -> Path:
    """Path of the pickled CLIMADA track with storm id ``sid``."""
    return TC_TRACK_DIR / f"{sid}.pkl"


def require(path: Path) -> Path:
    """Return ``path``, or raise an error that says how to obtain the file."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make data`, "
            "or see data/README.md for how to obtain this file."
        )
    return Path(path)
