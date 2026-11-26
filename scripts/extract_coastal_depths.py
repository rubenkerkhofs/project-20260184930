"""
Extract coastal flood depths (storm surge and tide) at every asset from the
Aqueduct Floods coastal inundation maps (REVISION_NOTES.md section 32).

Source: WRI Aqueduct Floods Hazard Maps v2 (Ward et al. 2020, Aqueduct Floods
Methodology), coastal inundation ("inuncoast"): extreme sea levels from the
Global Tide and Surge Reanalysis (Muis et al. 2016) plus sea-level rise and
land subsidence, 30 arcsec, single-band GeoTIFF, depth in metres, without flood
protection. https://aqueduct.wridata.org/AqueductFloods20/

Scenarios (model -> Aqueduct):
  present -> historical, with subsidence, hist
  ssp126  -> RCP4.5, with subsidence, 2080, median sea-level rise (Aqueduct has no RCP2.6)
  ssp585  -> RCP8.5, with subsidence, 2080, median sea-level rise
Return periods 2, 5, 10, 25, 50, 100, 250, 500 and 1000 years; the model's 200-year depth is
interpolated linearly in log(return period) between 100 and 250.

The files are downloaded once (about 1.3 GB, data/external/aqueduct/) and the depth statistics of
scripts/extract_flood_depths.py are computed in a window around every asset (the model uses the
mean within 1 km, as for river floods). NoData (-9999, sea and areas without coastal flooding) counts
as 0.

Writes data/processed/coastal_depths/coastal_depth_statistics.parquet and manifest.json.

Usage::

    python scripts/extract_coastal_depths.py
"""

import hashlib
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract_flood_depths import RADII_M, statistics  # noqa: E402

from prisk import paths  # noqa: E402

URL = "https://aqueduct.wridata.org/AqueductFloods20/{name}"
CACHE = paths.EXTERNAL / "aqueduct"
OUT = paths.PROCESSED / "coastal_depths"
AQUEDUCT_RP = [2, 5, 10, 25, 50, 100, 250, 500, 1000]
MODEL_RP = [2, 5, 10, 25, 50, 100, 200, 500, 1000]
SCENARIOS = {"present": "historical_wtsub_hist", "ssp126": "rcp4p5_wtsub_2080", "ssp585": "rcp8p5_wtsub_2080"}
WINDOW_DEG = 0.02  # half-width of the window read around each asset (covers 1 km at 30 arcsec)


def file_name(scenario: str, rp: int) -> str:
    suffix = "" if scenario == "present" else "_perc_50"
    return f"inuncoast_{SCENARIOS[scenario]}_rp{rp:04d}_0{suffix}.tif"


def download(name: str) -> Path:
    path = CACHE / name
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(URL.format(name=name), timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.rename(path)
    return path


def window_values(raster, lat: float, lon: float):
    """Depths (cm, as the river statistics expect) and pixel-centre coordinates around (lat, lon)."""
    from rasterio.transform import xy
    from rasterio.windows import from_bounds

    win = from_bounds(lon - WINDOW_DEG, lat - WINDOW_DEG, lon + WINDOW_DEG, lat + WINDOW_DEG, raster.transform)
    win = win.round_offsets().round_lengths()
    values = raster.read(1, window=win, boundless=True, fill_value=raster.nodata if raster.nodata is not None else 0)
    values = values.astype(float)
    if raster.nodata is not None:
        values[values == raster.nodata] = 0.0
    values[~np.isfinite(values) | (values < 0)] = 0.0
    rows, cols = np.indices(values.shape)
    transform = raster.window_transform(win)
    x, y = xy(transform, rows.ravel(), cols.ravel())
    return np.round(values.ravel() * 100).astype(np.int64), np.asarray(x), np.asarray(y)


def main() -> int:
    import rasterio

    assets = pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name="assets").drop_duplicates("asset_id")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, used = [], []
    for scenario in SCENARIOS:
        for rp in AQUEDUCT_RP:
            path = download(file_name(scenario, rp))
            used.append(path)
            print(f"  {path.name}", flush=True)
            with rasterio.open(path) as raster:
                for asset_id, lat, lon in assets[["asset_id", "latitude", "longitude"]].itertuples(index=False):
                    values, x, y = window_values(raster, float(lat), float(lon))
                    for k, v in statistics(values, x, y, float(lat), float(lon)).items():
                        rows.append({"asset_id": asset_id, "scenario": scenario, "return_period": rp,
                                     "statistic": k, "value": v})
    t = pd.DataFrame(rows)
    # 200-year depth: linear in log(return period) between 100 and 250 years
    key = ["asset_id", "scenario", "statistic"]
    w = t.pivot_table(index=key, columns="return_period", values="value")
    f = (np.log(200) - np.log(100)) / (np.log(250) - np.log(100))
    w[200] = w[100] + f * (w[250] - w[100])
    t = w[MODEL_RP].reset_index().melt(id_vars=key, var_name="return_period", value_name="value")
    t.to_parquet(OUT / "coastal_depth_statistics.parquet", index=False)
    manifest = {
        "source": "WRI Aqueduct Floods Hazard Maps v2, coastal inundation (Ward et al. 2020; GTSR, Muis et al. 2016)",
        "url": URL.format(name="<file>"), "files": [p.name for p in used],
        "scenarios": SCENARIOS, "sea_level_rise": "median (perc_50) for future scenarios",
        "return_periods": MODEL_RP, "rp200": "log-linear between 100 and 250 years",
        "statistics": f"as scripts/extract_flood_depths.py (pixel, max/p75/median/mean/wet within {RADII_M} m)",
        "built": date.today().isoformat(),
        "sha256_files": hashlib.sha256("".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in used).encode()).hexdigest(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {OUT.relative_to(paths.ROOT)}/coastal_depth_statistics.parquet ({len(t)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
