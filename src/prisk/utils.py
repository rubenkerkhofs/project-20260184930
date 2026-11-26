"""
Flood hazard: damage and downtime curves, return-period bins, and the basin
flood model with the cyclone coupling (see ``prisk.flood.tc_coupling``).
"""

from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from prisk import paths

RETURN_PERIODS = [5, 10, 25, 50, 100, 200, 500, 1000]


def convert_to_continous_damage(damage_curves: pd.DataFrame) -> pd.DataFrame:
    """Curves on a 1 cm depth grid (linear interpolation), indexed by depth."""
    continuous_curves = pd.DataFrame(
        {"index": range(0, int(max((damage_curves["depth"] + 0.01) * 100)))}
    )
    continuous_curves["index"] = continuous_curves["index"] / 100
    continuous_curves.set_index("index", inplace=True)
    continuous_curves = continuous_curves.merge(
        damage_curves, how="left", left_index=True, right_on="depth"
    )
    continuous_curves.interpolate(method="linear", inplace=True)
    continuous_curves.set_index("depth", inplace=True)
    return continuous_curves


@lru_cache(maxsize=None)
def flood_damage_curves() -> pd.DataFrame:
    """Depth-damage (``damage``) and depth-downtime (``production``, days) curves."""
    return convert_to_continous_damage(pd.read_excel(paths.DAMAGE_CURVES))


@lru_cache(maxsize=None)
def basin_geometries() -> dict:
    """HydroBASINS level-6 geometries by basin id."""
    import geopandas as gpd

    return gpd.read_file(paths.HYDROBASINS).set_index("HYBAS_ID")["geometry"].to_dict()


def return_period_bin_rates(return_periods) -> dict:
    """Annual rate of floods in each return-period bin.

    A flood at least as severe as the T-year flood occurs at rate 1/T. Assets are
    exposed to the flood depths of a discrete set of return periods T_1 < ... < T_n,
    so floods are simulated per bin [T_i, T_{i+1}) at rate 1/T_i - 1/T_{i+1}
    (and 1/T_n for the last bin), each with the depth of its lower bound T_i.
    Simulating every T_i at rate 1/T_i instead would count each severe flood once
    for every return period it exceeds.
    """
    return_periods = sorted(return_periods)
    exceedance = [1 / rp for rp in return_periods] + [0.0]
    return {rp: exceedance[i] - exceedance[i + 1] for i, rp in enumerate(return_periods)}


def _daily_climatology(discharge_data: pd.DataFrame) -> pd.DataFrame:
    """Drop day 366 so that one simulated year has 365 days, as in the kernel."""
    return discharge_data.iloc[:365]


def _daily_climatology(discharge_data: pd.DataFrame) -> pd.DataFrame:
    """Drop day 366 so that one simulated year has 365 days, as in the kernel."""
    return discharge_data.iloc[:365]


@lru_cache(maxsize=None)
def load_tc_coupling(path=None) -> dict:
    """Calibrated cyclone-flood coupling (see ``prisk.flood.tc_coupling``).

    Returns a dict with the per-basin ``alpha`` table, the historical cyclone
    entries ``tc_hits`` used to compute each basin's cyclone exposure, and the
    calibration settings ``meta``.
    """
    path = paths.ALPHA_PARAMS_TC if path is None else path
    sheets = pd.read_excel(path, sheet_name=None)
    meta = sheets["meta"].set_index("key")["value"].to_dict()
    hits = sheets["tc_hits"]
    hits["time"] = pd.to_datetime(hits["time"])
    return {"alpha": sheets["alpha"], "tc_hits": hits, "meta": meta}


def non_homogenous_poisson_hawkes_events(
    discharge_data: pd.DataFrame,
    base_yearly_arrival_rate: float,
    years: int,
    tc_event_times: list,
    tc_event_tracks: list,
    return_period: Optional[float] = None,
    coupling: Optional[dict] = None,
) -> pd.DataFrame:
    """Simulate flood events per basin, with an elevated rate after tropical cyclones.

    Floods follow a non-homogeneous Poisson process whose seasonal profile is the
    daily discharge climatology. For ``window`` days after a simulated cyclone
    enters a basin, the rate is multiplied by the basin's calibrated ``alpha``. The
    background rate is scaled so that the average annual rate equals
    ``base_yearly_arrival_rate`` (see ``prisk.flood.tc_coupling``).

    Parameters
    ----------
    discharge_data : DataFrame
        Daily discharge climatology (day of year x basin).
    base_yearly_arrival_rate : float
        Target annual rate of floods (see ``return_period_bin_rates``).
    years : int
        Number of years to simulate.
    tc_event_times : list of int
        Simulation day on which each cyclone track starts.
    tc_event_tracks : list of DataFrame
        Track of each cyclone: columns ``lon``, ``lat`` and ``offset_days`` (days
        since the start of the track).
    return_period : float, optional
        Return period whose flood depth these events take; defaults to
        1 / base_yearly_arrival_rate.
    coupling : dict, optional
        Calibrated coupling (``load_tc_coupling``); loaded from
        ``data/processed/alpha_params_tc.xlsx`` by default.

    Returns
    -------
    DataFrame with one row per flood event: ``day``, ``basin``, ``events``,
    ``return_period``, ``hawkes`` (True for cyclone-induced events),
    ``bg_rate`` and ``alpha_parameter``.
    """
    if return_period is None:
        return_period = 1 / base_yearly_arrival_rate
    model = FloodModel(discharge_data, load_tc_coupling() if coupling is None else coupling)
    entries = model.cyclone_entries(tc_event_times, tc_event_tracks)
    return model.events(base_yearly_arrival_rate, years, entries, return_period)


class FloodModel:
    """Basin flood model with cyclone coupling (see ``prisk.flood.tc_coupling``).

    Everything that does not change between runs (seasonal profiles, alpha, the
    basins' cyclone exposure, the spatial index of the basins) is computed once.
    """

    def __init__(self, discharge_data: pd.DataFrame, coupling: dict):
        from prisk.flood import tc_coupling

        self.window = int(coupling["meta"]["window_days"])
        calibration_years = float(coupling["meta"]["calibration_years"])
        alpha_by_basin = coupling["alpha"].set_index("basin")["alpha"].to_dict()
        hits = coupling["tc_hits"]
        hit_days = (hits.time.dt.dayofyear - 1).clip(upper=364).groupby(hits.basin)

        discharge_data = _daily_climatology(discharge_data)
        self.basins = [int(b) for b in discharge_data.columns]
        self.profile = (discharge_data / discharge_data.mean()).to_numpy()  # 365 x basins, mean 1
        self.alphas = np.array([float(alpha_by_basin.get(b, 1.0)) for b in self.basins])
        exposure = np.array([
            tc_coupling.exposure_weight(hit_days.get_group(b) if b in hit_days.groups else [],
                                        self.profile[:, i], calibration_years, self.window)
            for i, b in enumerate(self.basins)
        ])
        # r_b = R * rate_factor_b (see tc_coupling.background_rate)
        self.rate_factor = np.array([tc_coupling.background_rate(1.0, a, e)
                                     for a, e in zip(self.alphas, exposure)])
        self._index = None
        self._entry_cache = {}

    def cyclone_entries(self, tc_event_times, tc_event_tracks) -> dict:
        """Simulation day on which each cyclone enters each basin it passes through."""
        from prisk.flood import tc_coupling

        entries = {basin: [] for basin in self.basins}
        if len(tc_event_tracks) and self._index is None:
            self._index = tc_coupling.BasinIndex(basin_geometries(), self.basins)
        for start_day, track in zip(tc_event_times, tc_event_tracks):
            key = id(track)
            if key not in self._entry_cache:  # (the cache also holds the track, so ids stay unique)
                self._entry_cache[key] = (track, self._index.entries(track.lon, track.lat, track.offset_days))
            for basin, offset in self._entry_cache[key][1].items():
                entries[basin].append(int(start_day + np.floor(offset)))
        return entries

    def events(self, base_yearly_arrival_rate: float, years: int, entries: dict,
               return_period: float) -> pd.DataFrame:
        """Flood events of one return-period bin (see non_homogenous_poisson_hawkes_events)."""
        bg_rates = base_yearly_arrival_rate * self.rate_factor
        # Background floods: Poisson counts with the seasonal daily rate. (This is
        # the exact form of thinning a Poisson process at the peak rate.) A day has
        # at most one flood event.
        counts = np.random.poisson(np.tile(self.profile, (years, 1)) * (bg_rates / 365)[None, :])
        flood_day, flood_basin = np.nonzero(counts)
        frames = [pd.DataFrame({
            "basin": np.asarray(self.basins)[flood_basin], "events": 1, "return_period": return_period,
            "bg_rate": bg_rates[flood_basin], "alpha_parameter": self.alphas[flood_basin],
            "day": flood_day, "hawkes": False,
        })]
        for i, basin_id in enumerate(self.basins):
            alpha = self.alphas[i]
            if alpha <= 1.0 or not entries[basin_id]:
                continue
            # Extra events: rate (alpha - 1) x seasonal background rate in the window
            days = np.asarray(entries[basin_id])[:, None] + np.arange(self.window)[None, :]
            extra_rate = (alpha - 1) * (bg_rates[i] / 365) * self.profile[days % 365, i]
            extra_days = days[np.random.poisson(extra_rate) > 0]
            if len(extra_days):
                frames.append(pd.DataFrame({
                    "basin": basin_id, "events": 1, "return_period": return_period,
                    "bg_rate": bg_rates[i], "alpha_parameter": alpha,
                    "day": extra_days, "hawkes": True,
                }))
        events = pd.concat(frames, ignore_index=True)
        if events.empty:
            return pd.DataFrame()
        return events.sort_values("day", kind="stable").reset_index(drop=True)
