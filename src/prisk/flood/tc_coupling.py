"""
Coupling between tropical cyclones and river floods.

Model
-----
In basin ``b`` floods arrive as a non-homogeneous Poisson process with daily rate

    lambda_b(t) = r_b * g_b(t)                      on ordinary days,
    lambda_b(t) = alpha_b * r_b * g_b(t)            for WINDOW_DAYS days after a cyclone
                                                    enters the basin,

where ``g_b`` is the seasonal profile of river discharge (mean 1 over the year) and
``alpha_b >= 1`` is the cyclone multiplier. The background rate ``r_b`` is chosen
such that the *average* annual rate equals the target rate ``R`` of the return
period being simulated:

    r_b = R / (1 + (alpha_b - 1) * e_b),

    e_b = (expected annual number of cyclone entries into basin b)
          * E[ sum of g_b over the WINDOW_DAYS days after an entry ] / 365.

Calibration (``calibrate_alpha``)
---------------------------------
Flood events are the onsets of runs of daily discharge above the basin's
``quantile`` threshold. ``alpha_b`` is the ratio of the flood onsets observed in
the cyclone windows to the onsets *expected* in those windows from the
month-specific baseline rate estimated on all other days (indirect
standardisation). Comparing with the average of all other days instead would
attribute the monsoon season, in which most cyclones and most floods occur, to
the cyclones. Small samples are shrunk towards 1 with a Gamma(k, k) prior:

    alpha_b = max(1, (O_b + k) / (E_b + k)).
"""

from typing import Dict, Iterable

import numpy as np
import pandas as pd
import shapely

WINDOW_DAYS = 5


class BasinIndex:
    """Spatial index of basin polygons, to find the basins that tracks pass through."""

    def __init__(self, basin_geometries: Dict[int, "shapely.Geometry"], basin_ids: Iterable[int]):
        # Basins without a polygon cannot be entered by a track
        self.basin_ids = np.array([int(b) for b in basin_ids if int(b) in basin_geometries])
        self.geometries = [basin_geometries[b] for b in self.basin_ids]
        self.tree = shapely.STRtree(self.geometries)

    def entries(self, lon, lat, offset_days) -> Dict[int, float]:
        """Earliest time (``offset_days``) at which a track is inside each basin it enters."""
        points = shapely.points(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        point_idx, basin_idx = self.tree.query(points, predicate="within")
        if len(point_idx) == 0:
            return {}
        frame = pd.DataFrame({"basin": self.basin_ids[basin_idx], "offset": np.asarray(offset_days)[point_idx]})
        return frame.groupby("basin")["offset"].min().to_dict()


def track_points(track) -> pd.DataFrame:
    """Longitude, latitude and time since the first track point (days) of a CLIMADA track."""
    time = pd.to_datetime(track.time.values)
    return pd.DataFrame(
        {
            "lon": np.asarray(track.lon.values, dtype=float),
            "lat": np.asarray(track.lat.values, dtype=float),
            "offset_days": (time - time[0]) / pd.Timedelta(days=1),
            "time": time,
        }
    )


def basin_tc_hits(tracks, index: BasinIndex) -> pd.DataFrame:
    """Time at which every track first enters every basin it passes through.

    Returns a DataFrame with columns ``basin``, ``sid`` and ``time``.
    """
    rows = []
    for track in tracks:
        points = track_points(track)
        for basin, offset in index.entries(points.lon, points.lat, points.offset_days).items():
            rows.append(
                {"basin": basin, "sid": track.attrs["sid"],
                 "time": points.time.iloc[0] + pd.Timedelta(days=offset)}
            )
    return pd.DataFrame(rows, columns=["basin", "sid", "time"])


def flood_onsets(discharge: pd.Series, quantile: float = 0.9) -> pd.Series:
    """Days on which discharge rises above its ``quantile`` threshold (onset of a flood)."""
    above = discharge >= discharge.quantile(quantile)
    return above & ~above.shift(1, fill_value=False)


def window_mask(dates: pd.DatetimeIndex, hit_times: Iterable, window: int = WINDOW_DAYS) -> np.ndarray:
    """True on the ``window`` days starting on the day of each cyclone entry."""
    mask = np.zeros(len(dates), dtype=bool)
    hit_days = pd.DatetimeIndex(pd.to_datetime(list(hit_times))).normalize()
    positions = dates.searchsorted(hit_days)
    for pos in positions:
        mask[pos:pos + window] = True
    return mask


def calibrate_alpha(
    discharge: pd.DataFrame,
    hits: pd.DataFrame,
    window: int = WINDOW_DAYS,
    quantile: float = 0.9,
    prior_strength: float = 2.0,
) -> pd.DataFrame:
    """Estimate the cyclone multiplier ``alpha`` for every basin (column) in ``discharge``.

    Parameters
    ----------
    discharge : DataFrame
        Daily discharge, one column per basin, indexed by date.
    hits : DataFrame
        Cyclone entries into basins (``basin_tc_hits``), restricted to the period of
        ``discharge``.
    window : int
        Number of days after a cyclone entry with an elevated flood rate.
    quantile : float
        Discharge quantile that defines a flood.
    prior_strength : float
        Strength ``k > 0`` of the Gamma(k, k) prior that shrinks alpha towards 1.
    """
    assert prior_strength > 0, "prior_strength must be positive"
    dates = pd.DatetimeIndex(discharge.index).normalize()
    months = dates.month.values
    years = (dates[-1] - dates[0]).days / 365.25
    rows = []
    for column in discharge.columns:
        basin = int(column)
        onsets = flood_onsets(pd.Series(discharge[column].values, index=dates), quantile).values
        basin_hits = hits[hits.basin == basin]
        in_window = window_mask(dates, basin_hits.time, window)
        # month-specific baseline onset probability from days outside cyclone windows
        baseline = pd.Series(onsets[~in_window]).groupby(months[~in_window]).mean()
        expected = baseline.reindex(months[in_window]).fillna(0).sum()
        observed = int(onsets[in_window].sum())
        alpha = max(1.0, (observed + prior_strength) / (expected + prior_strength))
        rows.append(
            {
                "basin": basin,
                "alpha": alpha,
                "n_storms": int(basin_hits.sid.nunique()),
                "observed_onsets": observed,
                "expected_onsets": float(expected),
                "naive_alpha": _naive_ratio(onsets, in_window),
                "tc_entries_per_year": len(basin_hits) / years,
            }
        )
    return pd.DataFrame(rows)


def _naive_ratio(onsets: np.ndarray, in_window: np.ndarray) -> float:
    """Ratio of onset rates inside and outside cyclone windows, ignoring seasonality
    (the estimator of the original submission, for comparison only)."""
    if in_window.sum() == 0 or (~in_window).sum() == 0:
        return np.nan
    outside = onsets[~in_window].mean()
    return onsets[in_window].mean() / outside if outside > 0 else np.nan


def exposure_weight(hit_days_of_year: Iterable[int], seasonal_profile: np.ndarray,
                    n_years: float, window: int = WINDOW_DAYS) -> float:
    """``e_b``: annual sum of the seasonal profile over cyclone windows, divided by 365.

    ``hit_days_of_year`` are the 0-based days of the year of the historical cyclone
    entries into the basin over ``n_years`` years; ``seasonal_profile`` has 365 values
    with mean 1.
    """
    days = np.asarray(list(hit_days_of_year), dtype=int)
    if len(days) == 0:
        return 0.0
    window_days = (days[:, None] + np.arange(window)[None, :]) % len(seasonal_profile)
    return float(seasonal_profile[window_days].sum() / n_years / 365)


def background_rate(target_rate: float, alpha: float, exposure: float) -> float:
    """Background annual rate ``r_b`` such that the average rate equals ``target_rate``."""
    return target_rate / (1 + (alpha - 1) * exposure)
