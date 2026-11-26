"""
Extract river-flood depths at every asset from the GIRI flood hazard maps.

Source: Global Infrastructure Resilience Index (GIRI), CDRI / UNEP-GRID, river
flood hazard model of Alfieri et al. (Continuum hydrological model), 3 arcsec
(~90 m), return periods 2-1000 years, for the current climate and two future
scenarios (2051-2100): SSP1-2.6 and SSP5-8.5. Licence CC BY 3.0 IGO.
Served by the GIRI GeoServer (WCS 2.0.1, coverages
``unepgrid__global_<pc|rcp26|rcp85>_h<T>glob``; depth in integer centimetres).

The full window around every asset (0.012 degrees each way) is downloaded once
per location and coverage and cached in data/external/giri_windows/ (.npz), so
the script can be interrupted and restarted. Several statistics are computed
(`statistics`): the asset's own pixel; max, 75th percentile, median, mean and
wet share within 100, 250, 500 and 1,000 m; and the legacy statistic of
Kerkhofs et al. (2025), the maximum within 0.01 degrees (it reproduces the
present-day depths of the original workbook exactly).

Writes data/processed/flood_depths/flood_depth_statistics.parquet (all
statistics, long format), flood_depths.csv (one row per asset and scenario,
depth in metres per return period, for ``--statistic``) and manifest.json.

Usage::

    python scripts/extract_flood_depths.py            # all assets, all scenarios
    python scripts/extract_flood_depths.py --check    # compare with the original workbooks
    python scripts/extract_flood_depths.py --statistic p75_250
"""

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths  # noqa: E402

WCS = "https://giri.unepgrid.ch/geoserver/wcs"
RETURN_PERIODS = [2, 5, 10, 25, 50, 100, 200, 500, 1000]
SCENARIOS = {"present": "pc", "ssp126": "rcp26", "ssp585": "rcp85"}  # model name -> GIRI layer name
BUFFER_DEG = 0.01  # legacy statistic: maximum within 0.01 degrees (Kerkhofs et al. 2025)
WINDOW_DEG = 0.012  # half-width of the downloaded window (covers RADII_M and the legacy circle)
RADII_M = [100, 250, 500, 1000]
DEFAULT_STATISTIC = "legacy"  # base case (authors, 2026-11-09, REVISION_NOTES.md section 35); the model reads Parameters.flood_depth_statistic
WINDOWS = paths.EXTERNAL / "giri_windows"
STATISTICS = paths.FLOOD_DEPTH_STATISTICS


def coverage_id(scenario: str, return_period: int) -> str:
    return f"unepgrid__global_{SCENARIOS[scenario]}_h{return_period}glob"


def fetch_window(cov: str, lat: float, lon: float, half: float, retries: int = 5) -> tuple:
    """Depths (cm) and pixel-centre coordinates of coverage ``cov`` in a square of half-width
    ``half`` degrees around (lat, lon)."""
    import rasterio
    from rasterio.transform import xy

    query = urllib.parse.urlencode([
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", cov),
        ("subset", f"Long({lon - half},{lon + half})"),
        ("subset", f"Lat({lat - half},{lat + half})"), ("format", "image/tiff"),
    ])
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{WCS}?{query}", timeout=60) as response:
                content = response.read()
            with rasterio.MemoryFile(io.BytesIO(content)) as memory, memory.open() as raster:
                values = raster.read(1).astype(np.int32)
                if raster.nodata is not None:
                    values[values == int(raster.nodata)] = 0
                rows, cols = np.indices(values.shape)
                x, y = xy(raster.transform, rows.ravel(), cols.ravel())
            return np.maximum(values.ravel(), 0), np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def location_window(lat: float, lon: float) -> dict:
    """Raw GIRI windows of every scenario and return period at one location (cached as .npz)."""
    key = hashlib.sha256(f"{lat:.6f},{lon:.6f},{WINDOW_DEG}".encode()).hexdigest()[:16]
    cache = WINDOWS / f"{key}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    out = {}
    for s in SCENARIOS:
        for rp in RETURN_PERIODS:
            values, x, y = fetch_window(coverage_id(s, rp), lat, lon, WINDOW_DEG)
            out[f"{s}_{rp}"] = values.astype(np.int32)
            out.setdefault("x", x)
            out.setdefault("y", y)
            if len(x) != len(out["x"]) or not np.allclose(x, out["x"]):
                raise ValueError(f"coverages of {lat}, {lon} are on different grids")
    WINDOWS.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(cache)
    return out


def statistics(values_cm: np.ndarray, x: np.ndarray, y: np.ndarray, lat: float, lon: float) -> dict:
    """Depth statistics (m) of one map around an asset:

    * ``legacy``: maximum over the pixels whose centre lies within 0.01 degrees (Kerkhofs et al. 2025);
    * ``pixel``: the pixel that contains the asset (nearest pixel centre);
    * ``<stat>_<r>``: max, p75, median, mean depth and wet share (``wet``) over the pixels whose centre
      lies within r metres (r in RADII_M).
    """
    depth = values_cm / 100.0
    dx = (x - lon) * 111_320.0 * np.cos(np.radians(lat))
    dy = (y - lat) * 110_570.0
    metres = np.hypot(dx, dy)
    out = {"pixel": float(depth[np.argmin(metres)])}
    legacy = np.hypot(x - lon, y - lat) <= BUFFER_DEG
    out["legacy"] = float(depth[legacy].max()) if legacy.any() else 0.0
    for r in RADII_M:
        inside = metres <= r
        d = depth[inside] if inside.any() else depth[[np.argmin(metres)]]
        out[f"max_{r}"] = float(d.max())
        out[f"p75_{r}"] = float(np.quantile(d, 0.75))
        out[f"median_{r}"] = float(np.median(d))
        out[f"mean_{r}"] = float(d.mean())
        out[f"wet_{r}"] = float((d > 0).mean())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract GIRI river-flood depths at the assets.")
    parser.add_argument("--workers", type=int, default=8, help="parallel requests (be gentle with the server)")
    parser.add_argument("--check", action="store_true", help="compare with the original supply-chain workbooks")
    parser.add_argument("--statistic", default=DEFAULT_STATISTIC,
                        help="statistic written to flood_depths.csv (see `statistics`; default %(default)s)")
    args = parser.parse_args()

    assets = pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name="assets")
    locations = assets[["latitude", "longitude"]].drop_duplicates().itertuples(index=False)
    locations = [(float(lat), float(lon)) for lat, lon in locations]
    WINDOWS.mkdir(parents=True, exist_ok=True)
    print(f"{len(assets)} assets at {len(locations)} locations, {len(SCENARIOS)} scenarios x "
          f"{len(RETURN_PERIODS)} return periods")

    def stats_at(location):
        lat, lon = location
        w = location_window(lat, lon)
        return {(s, rp): statistics(w[f"{s}_{rp}"], w["x"], w["y"], lat, lon)
                for s in SCENARIOS for rp in RETURN_PERIODS}

    results, done = {}, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for location, stats in zip(locations, pool.map(stats_at, locations)):
            results[location] = stats
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(locations)} locations", flush=True)

    long = []
    for asset_id, lat, lon in assets[["asset_id", "latitude", "longitude"]].drop_duplicates("asset_id").itertuples(index=False):
        for (scenario, rp), stats in results[(float(lat), float(lon))].items():
            long.extend({"asset_id": asset_id, "scenario": scenario, "return_period": rp, "statistic": k,
                         "value": v} for k, v in stats.items())
    long = pd.DataFrame(long)
    paths.FLOOD_DEPTHS.parent.mkdir(parents=True, exist_ok=True)
    long.to_parquet(STATISTICS, index=False)
    if args.statistic not in set(long.statistic):
        parser.error(f"unknown statistic {args.statistic!r}; one of {sorted(set(long.statistic))}")

    chosen = long[long.statistic == args.statistic].pivot_table(
        index=["asset_id", "scenario"], columns="return_period", values="value").reset_index()
    rows = []
    for asset_id in assets["asset_id"]:  # one row per workbook row (as before), all scenarios
        for scenario in SCENARIOS:
            rows.append({"asset_id": asset_id, "scenario": scenario})
    table = pd.DataFrame(rows).merge(chosen, on=["asset_id", "scenario"], how="left")[["asset_id", "scenario", *RETURN_PERIODS]]
    table.to_csv(paths.FLOOD_DEPTHS, index=False)
    manifest = {
        "source": "GIRI river flood hazard maps (CDRI / UNEP-GRID; Alfieri et al.), 3 arcsec",
        "service": WCS,
        "coverages": {s: [coverage_id(s, rp) for rp in RETURN_PERIODS] for s in SCENARIOS},
        "scenario_periods": {"present": "current climate", "ssp126": "2051-2100", "ssp585": "2051-2100"},
        "licence": "CC BY 3.0 IGO",
        "window_degrees": WINDOW_DEG,
        "statistic": args.statistic,
        "statistics": "flood_depth_statistics.parquet: pixel (the asset's pixel), legacy (maximum within "
                      f"{BUFFER_DEG} degrees, Kerkhofs et al. 2025), max/p75/median/mean/wet within {RADII_M} m",
        "n_assets": len(assets),
        "extracted": date.today().isoformat(),
        "sha256": hashlib.sha256(paths.FLOOD_DEPTHS.read_bytes()).hexdigest(),
        "sha256_statistics": hashlib.sha256(STATISTICS.read_bytes()).hexdigest(),
    }
    (paths.FLOOD_DEPTHS.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {paths.FLOOD_DEPTHS.relative_to(paths.ROOT)} ({args.statistic}) and {STATISTICS.name}")

    if args.check:
        compare_with_workbooks(table)
    return 0


def compare_with_workbooks(table: pd.DataFrame) -> None:
    """Differences between the extracted depths and the flood sheets of the original workbooks."""
    old_names = {"present": "present", "ssp126": "rcp26", "ssp585": "rcp85"}
    for scenario, old in old_names.items():
        path = paths.SUPPLY_CHAINS / f"supply-chain-{old}.xlsx"
        if not path.exists():
            continue
        sheet = pd.read_excel(path, sheet_name="flood exposure")
        sheet["asset_id"] = sheet.asset_id.astype(str).str.replace("T0", "T")
        new = table[table.scenario == scenario].set_index("asset_id")[RETURN_PERIODS]
        old_depths = sheet.drop_duplicates("asset_id").set_index("asset_id").reindex(new.index)[RETURN_PERIODS]
        diff = (new - old_depths).abs()
        print(f"{scenario} vs {path.name}: max abs difference {np.nanmax(diff.values):.3f} m, "
              f"assets differing by > 1 cm: {int((diff > 0.01).any(axis=1).sum())} of {len(new)}")


if __name__ == "__main__":
    sys.exit(main())
