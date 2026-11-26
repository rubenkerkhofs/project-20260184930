"""Coastal floods: storm surge and extreme sea levels (REVISION_NOTES.md section 32).

Depths: WRI Aqueduct Floods coastal inundation maps (scripts/extract_coastal_depths.py),
the same depth statistic as the river floods (mean within 1 km); present climate, RCP4.5
(for SSP1-2.6; Aqueduct has no RCP2.6) and RCP8.5 in 2080 with subsidence and median
sea-level rise.

Events (map-based, as the river floods): coastal assets are grouped into segments of at
most ``segment_km`` across (complete linkage); every segment has its own Poisson events per
return-period bin (``utils.return_period_bin_rates``), and one event floods every asset of
the segment with its depth at that return period. Surge on India's coasts comes with
cyclones: the day of the year of an event follows the monthly genesis of cyclones in that
sea (Bay of Bengal or Arabian Sea) in the IBTrACS event set (original tracks).

Protection: the coastal depth at the protection return period in the present climate (as
for river floods). The flood is passed to the asset as a FloodEvent with depth
``flood_protection + excess``, so that damage and downtime use the excess over the coastal
protection with the asset's flood curves (and functionality threshold).
"""

from functools import lru_cache
from typing import Dict, List

import numpy as np
import pandas as pd

from prisk import paths

COASTAL_STATISTICS = paths.PROCESSED / "coastal_depths" / "coastal_depth_statistics.parquet"
EAST_COAST_LON = 77.5  # Kanyakumari: east of it the Bay of Bengal, west the Arabian Sea


@lru_cache(maxsize=None)
def _statistics() -> pd.DataFrame:
    return pd.read_parquet(paths.require(COASTAL_STATISTICS))


@lru_cache(maxsize=None)
def depths(scenario: str, statistic: str) -> pd.DataFrame:
    """Coastal depth (m) per asset (index asset_id) and return period (columns)."""
    t = _statistics()
    t = t[(t.scenario == scenario) & (t.statistic == statistic)]
    if t.empty:
        raise ValueError(f"no coastal depths for {scenario!r} / {statistic!r}")
    w = t.pivot_table(index="asset_id", columns="return_period", values="value")
    w.columns = [int(c) for c in w.columns]
    return w


@lru_cache(maxsize=None)
def month_weights() -> Dict[str, np.ndarray]:
    """Share of cyclone geneses per calendar month, Bay of Bengal and Arabian Sea (original IBTrACS tracks)."""
    cat = pd.read_parquet(paths.require(paths.TC_CATALOGUE))
    cat = cat[cat.orig_event_flag]
    month = pd.to_datetime(cat.time).dt.month
    out = {}
    for sea, mask in (("bay", cat.lon >= EAST_COAST_LON), ("arabian", cat.lon < EAST_COAST_LON)):
        counts = month[mask].value_counts().reindex(range(1, 13), fill_value=0).to_numpy(dtype=float)
        out[sea] = counts / counts.sum()
    return out


def segments(lat: np.ndarray, lon: np.ndarray, segment_km: float) -> np.ndarray:
    """Segment label of every coastal asset: complete-linkage clusters at most segment_km across,
    separately for the two seas."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    from prisk.experiment import distances_km

    labels = np.zeros(len(lat), dtype=int)
    next_label = 0
    for east in (True, False):
        idx = np.flatnonzero((lon >= EAST_COAST_LON) == east)
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            labels[idx] = next_label
            next_label += 1
            continue
        d = distances_km(lat[idx], lon[idx], lat[idx], lon[idx])
        np.fill_diagonal(d, 0.0)
        z = linkage(squareform((d + d.T) / 2, checks=False), method="complete")
        cl = fcluster(z, t=segment_km, criterion="distance")
        labels[idx] = cl - 1 + next_label
        next_label += cl.max()
    return labels


def events(n_segments: int, seas: List[str], years: int, rng: np.random.Generator,
           return_periods: List[int]) -> pd.DataFrame:
    """Coastal flood events: segment, return period (lower bound of its bin) and day."""
    from prisk.utils import return_period_bin_rates

    weights = month_weights()
    month_start = np.concatenate([[0], np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])])
    rows = []
    for s in range(n_segments):
        w = weights[seas[s]]
        for rp, rate in return_period_bin_rates(return_periods).items():
            for _ in range(rng.poisson(rate * years)):
                year = rng.integers(0, years)
                m = rng.choice(12, p=w)
                day = year * 365 + month_start[m] + rng.integers(0, month_start[m + 1] - month_start[m])
                rows.append((s, rp, int(day)))
    return pd.DataFrame(rows, columns=["segment", "return_period", "day"])
