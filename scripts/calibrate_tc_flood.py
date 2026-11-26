"""
Calibrate the coupling between tropical cyclones and river floods.

For every river basin, estimates the multiplier ``alpha`` of the flood rate in
the days after a cyclone enters the basin (see ``prisk.flood.tc_coupling`` for
the model and the estimator), from

- daily GloFAS discharge per basin (data/external/india_basins_timeseries.csv), and
- the historical (non-synthetic) cyclone tracks of the event set
  (data/processed/tc_event_set, data/external/tc_tracks/*.pkl).

Writes data/processed/alpha_params_tc.xlsx with three sheets:

- ``alpha``    one row per basin: alpha, number of storms, observed and expected
               flood onsets in cyclone windows, the naive (unstandardised) ratio;
- ``tc_hits``  every historical cyclone entry into a basin (basin, storm id, time);
- ``meta``     the calibration settings.

Usage::

    python scripts/calibrate_tc_flood.py                  # defaults used in the paper
    python scripts/calibrate_tc_flood.py --window 7       # sensitivity analysis
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths  # noqa: E402
from prisk.flood import tc_coupling  # noqa: E402


def load_discharge() -> pd.DataFrame:
    discharge = pd.read_csv(paths.require(paths.DISCHARGE_TIMESERIES), index_col="time")
    discharge.index = pd.to_datetime(discharge.index)
    return discharge.apply(pd.to_numeric, errors="coerce").sort_index()


def load_historical_tracks():
    catalogue = pd.read_parquet(paths.TC_CATALOGUE)
    sids = catalogue.loc[catalogue.orig_event_flag, "sid"]
    tracks = []
    for sid in sids:
        with open(paths.require(paths.tc_track_file(sid)), "rb") as f:
            tracks.append(pickle.load(f))
    return tracks


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the cyclone-flood coupling.")
    parser.add_argument("--window", type=int, default=tc_coupling.WINDOW_DAYS,
                        help="days after a cyclone entry with an elevated flood rate")
    parser.add_argument("--quantile", type=float, default=0.9, help="discharge quantile that defines a flood")
    parser.add_argument("--prior-strength", type=float, default=2.0,
                        help="strength k of the Gamma(k, k) prior that shrinks alpha towards 1")
    parser.add_argument("--output", type=Path, default=paths.ALPHA_PARAMS_TC)
    args = parser.parse_args()

    # Calibrate on the period covered by both the discharge record and the event set
    first_season, last_season = json.loads(paths.TC_MANIFEST.read_text())["seasons"]
    discharge = load_discharge()
    discharge = discharge.loc[f"{first_season}-01-01":f"{last_season}-12-31"]
    start, end = discharge.index.min(), discharge.index.max()
    basins = gpd.read_file(paths.HYDROBASINS).set_index("HYBAS_ID").geometry.to_dict()
    index = tc_coupling.BasinIndex(basins, discharge.columns)

    print("Finding cyclone entries into basins ...")
    hits = tc_coupling.basin_tc_hits(load_historical_tracks(), index)
    hits = hits[(hits.time >= start) & (hits.time <= end + pd.Timedelta(days=1))].reset_index(drop=True)

    print("Estimating alpha per basin ...")
    alpha = tc_coupling.calibrate_alpha(discharge, hits, window=args.window,
                                        quantile=args.quantile, prior_strength=args.prior_strength)
    years = (end - start).days / 365.25
    meta = pd.DataFrame(
        [
            ("window_days", args.window),
            ("flood_quantile", args.quantile),
            ("prior_strength", args.prior_strength),
            ("calibration_start", start.date().isoformat()),
            ("calibration_end", end.date().isoformat()),
            ("calibration_years", round(years, 4)),
            ("n_storms", int(hits.sid.nunique())),
        ],
        columns=["key", "value"],
    )
    with pd.ExcelWriter(args.output) as writer:
        alpha.to_excel(writer, sheet_name="alpha", index=False)
        hits.to_excel(writer, sheet_name="tc_hits", index=False)
        meta.to_excel(writer, sheet_name="meta", index=False)

    affected = alpha[alpha.n_storms > 0]
    print(f"\nCalibration period {start.date()} - {end.date()} ({years:.1f} years), "
          f"{hits.sid.nunique()} storms, {len(hits)} basin entries")
    print(f"Basins with at least one cyclone entry: {len(affected)} of {len(alpha)}")
    print(f"alpha > 1 in {(alpha.alpha > 1).sum()} basins; "
          f"median alpha among affected basins {affected.alpha.median():.2f}, max {alpha.alpha.max():.2f}")
    naive = affected.naive_alpha.replace([np.inf], np.nan)
    print(f"Naive (unstandardised) ratio among affected basins: median {naive.median():.2f}")
    print(f"Wrote {args.output.relative_to(paths.ROOT) if args.output.is_relative_to(paths.ROOT) else args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
