"""
Build the tropical-cyclone event set from the latest IBTrACS release.

Method
------
1. Read every North Indian Ocean storm of the seasons ``--start`` to ``--end``
   from IBTrACS v04r01 (``TCTracks.from_ibtracs_netcdf``, missing pressure and
   radius values estimated by CLIMADA). The default period 1980-<last complete
   season> covers the satellite era, in which the basin's record is reliable;
   the current, incomplete season is excluded because its storms carry
   provisional ids and tracks.
2. Interpolate every track to a 1-hour time step.
3. Generate ``--synthetic`` probabilistic variants per storm with CLIMADA's
   random-walk perturbation (``calc_perturbed_trajectories``) and land decay,
   using a fixed ``--seed``.
4. Estimate the annual rate of storms per Saffir-Simpson category from the
   historical storms of the same period.

Outputs
-------
data/processed/tc_event_set/catalogue.parquet  one row per track (historical and synthetic):
                                               storm id, name, category, start time and position
data/processed/tc_event_set/annual_rates.csv   annual rate of storms per category
data/processed/tc_event_set/manifest.json      CLIMADA version, IBTrACS file, issue date and
                                               SHA-256, period, seed, counts
data/external/tc_tracks/<sid>.pkl              the full tracks (CLIMADA xarray.Dataset)

The event set is deterministic given the IBTrACS file, the CLIMADA version and
the seed. IBTrACS is reissued regularly; ``--ibtracs-file`` rebuilds the set
from an archived copy, and ``--verify`` checks existing track files against the
catalogue.

Usage::

    python scripts/build_tc_event_set.py                   # latest IBTrACS release
    python scripts/build_tc_event_set.py --ibtracs-file IBTrACS.ALL.v04r01.nc
    python scripts/build_tc_event_set.py --verify
"""

import argparse
import datetime as dt
import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths  # noqa: E402

BASIN = "NI"
TIME_STEP_H = 1
DEFAULT_START = 1980
DEFAULT_SYNTHETIC = 10
DEFAULT_SEED = 54  # CLIMADA's default seed for calc_perturbed_trajectories
CATEGORIES = [-1, 0, 1, 2, 3, 4, 5]  # tropical depression, tropical storm, Saffir-Simpson 1-5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ibtracs_path(ibtracs_file=None) -> Path:
    """IBTrACS file in CLIMADA's data directory; downloads the latest release if absent."""
    import urllib.request

    from climada.hazard.tc_tracks import IBTRACS_FILE, IBTRACS_URL
    from climada.util.constants import SYSTEM_DIR

    if ibtracs_file is not None:
        target = Path(SYSTEM_DIR) / Path(ibtracs_file).name
        if Path(ibtracs_file).resolve() != target.resolve():
            shutil.copy(ibtracs_file, target)
        return target
    target = Path(SYSTEM_DIR) / IBTRACS_FILE
    if not target.exists():
        print(f"Downloading {IBTRACS_FILE} ...")
        urllib.request.urlretrieve(f"{IBTRACS_URL}/{IBTRACS_FILE}", target)
    return target


def ibtracs_issue_date(path: Path) -> str:
    import xarray as xr

    with xr.open_dataset(path) as ds:
        return str(ds.attrs.get("date_issued", ""))


def catalogue_from_tracks(tracks) -> pd.DataFrame:
    """One row per track: identifiers, category and first track point."""
    rows = []
    for ds in tracks:
        rows.append(
            {
                "sid": ds.attrs["sid"],
                "name": ds.attrs["name"],
                "orig_event_flag": bool(ds.attrs["orig_event_flag"]),
                "category": int(ds.attrs["category"]),
                "time": pd.Timestamp(ds.time.values[0]),
                "lon": float(ds.lon.values[0]),
                "lat": float(ds.lat.values[0]),
                "max_sustained_wind": float(ds.max_sustained_wind.values[0]),
                "central_pressure": float(ds.central_pressure.values[0]),
                "n_points": int(ds.time.size),
            }
        )
    return pd.DataFrame(rows)


def annual_rates(catalogue: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Annual rate of historical storms per category over the seasons start-end."""
    historical = catalogue[catalogue.orig_event_flag]
    years = end - start + 1
    counts = historical.category.value_counts().reindex(CATEGORIES, fill_value=0)
    return pd.DataFrame(
        {"category": CATEGORIES, "n_storms": counts.values, "years": years,
         "annual_rate": counts.values / years}
    )


def compare(catalogue: pd.DataFrame, regenerated: pd.DataFrame) -> dict:
    """Storms whose first track point or category differ from the catalogue."""
    c = catalogue.set_index("sid")
    r = regenerated.set_index("sid")
    common = c.index.intersection(r.index)
    c, r = c.loc[common], r.loc[common]
    differs = (
        (c.time.values != r.time.values)
        | (np.abs(c.lon - r.lon) > 1e-6).values
        | (np.abs(c.lat - r.lat) > 1e-6).values
        | (c.category.values != r.category.values)
    )
    return {
        "missing": sorted(set(catalogue.sid) - set(regenerated.sid)),
        "different": sorted(common[differs].tolist()),
        "n_identical": int((~differs).sum()),
    }


def verify() -> int:
    catalogue = pd.read_parquet(paths.TC_CATALOGUE)
    present = {p.stem for p in paths.TC_TRACK_DIR.glob("*.pkl")}
    tracks = []
    for sid in catalogue.sid:
        if sid in present:
            with open(paths.tc_track_file(sid), "rb") as f:
                tracks.append(pickle.load(f))
    result = compare(catalogue, catalogue_from_tracks(tracks)) if tracks else {
        "missing": list(catalogue.sid), "different": [], "n_identical": 0}
    print(f"{result['n_identical']} of {len(catalogue)} tracks match the catalogue; "
          f"{len(result['missing'])} missing, {len(result['different'])} different")
    return 0 if not result["missing"] and not result["different"] else 1


def build(args) -> int:
    from importlib.metadata import version

    from climada.hazard import TCTracks

    ibtracs = ibtracs_path(args.ibtracs_file)
    end = args.end if args.end is not None else dt.date.today().year - 1
    print(f"IBTrACS file {ibtracs.name}, issued {ibtracs_issue_date(ibtracs)}")
    print(f"Reading {BASIN} storms of the seasons {args.start}-{end} ...")
    tracks = TCTracks.from_ibtracs_netcdf(
        basin=BASIN, year_range=(args.start, end), estimate_missing=True, file_name=ibtracs.name
    )
    n_historical = tracks.size
    print(f"  {n_historical} storms. Interpolating to a {TIME_STEP_H} h time step ...")
    tracks.equal_timestep(time_step_h=TIME_STEP_H)
    print(f"Generating {args.synthetic} synthetic tracks per storm (seed {args.seed}) ...")
    tracks.calc_perturbed_trajectories(nb_synth_tracks=args.synthetic, seed=args.seed)

    catalogue = catalogue_from_tracks(tracks.data)
    rates = annual_rates(catalogue, args.start, end)

    out = paths.TC_EVENT_SET
    out.mkdir(parents=True, exist_ok=True)
    if paths.TC_TRACK_DIR.exists():
        shutil.rmtree(paths.TC_TRACK_DIR)  # remove tracks of a previous event set
    paths.TC_TRACK_DIR.mkdir(parents=True)
    print(f"Writing {len(catalogue)} track files to {paths.TC_TRACK_DIR.relative_to(paths.ROOT)} ...")
    for ds in tracks.data:
        with open(paths.tc_track_file(ds.attrs["sid"]), "wb") as f:
            pickle.dump(ds, f)
    catalogue.to_parquet(paths.TC_CATALOGUE, index=False)
    rates.to_csv(paths.TC_ANNUAL_RATES, index=False)
    manifest = {
        "climada_version": version("climada"),
        "ibtracs_file": ibtracs.name,
        "ibtracs_date_issued": ibtracs_issue_date(ibtracs),
        "ibtracs_sha256": sha256(ibtracs),
        "basin": BASIN,
        "seasons": [args.start, end],
        "time_step_h": TIME_STEP_H,
        "estimate_missing": True,
        "nb_synth_tracks": args.synthetic,
        "seed": args.seed,
        "n_historical_storms": n_historical,
        "n_tracks": len(catalogue),
        "built": dt.date.today().isoformat(),
    }
    paths.TC_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print("\nAnnual rate of storms per category (historical, "
          f"{args.start}-{end}):\n{rates.to_string(index=False)}")
    print(f"\nWrote {out.relative_to(paths.ROOT)}/ and {len(catalogue)} track files")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the tropical-cyclone event set.")
    parser.add_argument("--ibtracs-file", type=Path, help="local IBTrACS netCDF (default: latest release)")
    parser.add_argument("--start", type=int, default=DEFAULT_START, help="first season")
    parser.add_argument("--end", type=int, help="last season (default: last complete season)")
    parser.add_argument("--synthetic", type=int, default=DEFAULT_SYNTHETIC, help="synthetic tracks per storm")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed of the perturbation")
    parser.add_argument("--verify", action="store_true", help="check existing track files against the catalogue")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do nothing if all track files of the catalogue are present")
    args = parser.parse_args()

    if args.verify:
        return verify()
    if args.skip_existing and paths.TC_CATALOGUE.exists():
        present = {p.stem for p in paths.TC_TRACK_DIR.glob("*.pkl")}
        if set(pd.read_parquet(paths.TC_CATALOGUE).sid) <= present:
            print("All track files of the event set are present.")
            return 0
        print("Track files missing: rebuilding the event set from the IBTrACS release in the manifest ...")
        manifest = json.loads(paths.TC_MANIFEST.read_text())
        args.start, args.end = manifest["seasons"]
        args.synthetic, args.seed = manifest["nb_synth_tracks"], manifest["seed"]
        code = build(args)
        return code or verify()
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
