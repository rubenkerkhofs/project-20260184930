import hashlib
import pickle
from functools import lru_cache
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd

from prisk import paths
from prisk.flood.tc_coupling import track_points
from prisk.kernel.message import TropicalCycloneEvent


@lru_cache(maxsize=None)
def mean_interarrival_days() -> dict:
    """Mean number of days between storms of each category, from the annual rates
    estimated on the historical storms of the event set (scripts/build_tc_event_set.py)."""
    rates = pd.read_csv(paths.TC_ANNUAL_RATES)
    rates = rates[rates.annual_rate > 0]
    return {int(c): 365.25 / r for c, r in zip(rates.category, rates.annual_rate)}


# Forcing level of each climate scenario in the Knutson et al. (2020) / Jewson (2021)
# projections, which CLIMADA provides per RCP forcing level (SSP1-2.6 -> 2.6, SSP5-8.5 -> 8.5).
KNUTSON_FORCING = {"ssp126": "2.6", "ssp585": "8.5"}


@lru_cache(maxsize=None)
def knutson_rate_multipliers(scenario: str, target_year: int, percentile: str = "50") -> dict:
    """Multiplier of the annual storm rate of each category in ``scenario`` and
    ``target_year`` relative to the event set's historical period.

    Frequency-only scaling of Knutson et al. (2020), converted to the baseline
    period by Jewson (2021), as in CLIMADA's ``TropCyclone.apply_climate_scenario_knu``:
    categories 4-5 change by the ``cat45`` factor; categories 0-3 by the factor that
    makes the total of categories 0-5 change by the ``cat05`` factor; tropical
    depressions (category -1) are unchanged. ``present`` returns no change.
    """
    rates = pd.read_csv(paths.TC_ANNUAL_RATES).set_index("category")["annual_rate"]
    if scenario == "present":
        return {int(c): 1.0 for c in rates.index}
    if scenario not in KNUTSON_FORCING:
        raise ValueError(f"no cyclone scaling defined for scenario {scenario!r}")
    import json

    from climada.hazard.tc_clim_change import get_knutson_scaling_factor

    baseline = tuple(json.loads(paths.TC_MANIFEST.read_text())["seasons"])
    change = {
        variable: get_knutson_scaling_factor(variable=variable, percentile=percentile, basin="NI",
                                             baseline=baseline).loc[target_year, KNUTSON_FORCING[scenario]]
        for variable in ("cat05", "cat45")
    }  # percent changes
    cat05 = rates[rates.index.isin(range(0, 6))].sum()
    cat45 = rates[rates.index.isin([4, 5])].sum()
    cat03 = rates[rates.index.isin(range(0, 4))].sum()
    change_03 = (change["cat05"] * cat05 - change["cat45"] * cat45) / cat03
    multipliers = {}
    for category in rates.index:
        if category in (4, 5):
            multipliers[int(category)] = float(1 + change["cat45"] / 100)
        elif 0 <= category <= 3:
            multipliers[int(category)] = float(1 + change_03 / 100)
        else:
            multipliers[int(category)] = 1.0
    if min(multipliers.values()) <= 0:
        raise ValueError("cyclone scaling gives non-positive rates; use a less extreme percentile")
    return multipliers



_TRACK_CACHE: dict = {}
_LOADED_IMPACT_FILES: set = set()


def centroid_key(assets: gpd.GeoDataFrame) -> str:
    """Stable identifier of a set of asset locations (the CLIMADA centroids of
    ``assets`` have exactly these longitudes and latitudes)."""
    lon = np.ascontiguousarray(assets.geometry.x, dtype=float)
    lat = np.ascontiguousarray(assets.geometry.y, dtype=float)
    return hashlib.sha256(lon.tobytes() + lat.tobytes()).hexdigest()[:16]


def track_impacts_file(key: str):
    return paths.TC_TRACK_DIR / f"impacts_{key}.npz"


def load_track_impacts(key: str) -> None:
    """Load the precomputed track points and wind fields for these asset locations
    (``precompute_track_impacts``) into the in-memory cache, once per process."""
    path = track_impacts_file(key)
    if key in _LOADED_IMPACT_FILES or not path.exists():
        return
    with np.load(path) as npz:  # each access of an npz key decompresses: read every array once
        data = {name: npz[name] for name in npz.files}
    p_ptr, w_ptr = data["point_ptr"], data["wind_ptr"]
    for n, sid in enumerate(data["sids"]):
        points = pd.DataFrame({
            "lon": data["lon"][p_ptr[n]:p_ptr[n + 1]],
            "lat": data["lat"][p_ptr[n]:p_ptr[n + 1]],
            "offset_days": data["offset_days"][p_ptr[n]:p_ptr[n + 1]],
        })
        _TRACK_CACHE[(key, str(sid))] = (points, data["wind_idx"][w_ptr[n]:w_ptr[n + 1]],
                                         data["wind"][w_ptr[n]:w_ptr[n + 1]])
    _LOADED_IMPACT_FILES.add(key)


def precompute_track_impacts(assets: gpd.GeoDataFrame) -> None:
    """Compute the points and the wind speed at every asset of all tracks of the
    event set, and store them next to the track files. Simulations then only look
    up the sampled tracks."""
    path = track_impacts_file(centroid_key(assets))
    if path.exists():
        return
    sim = TropicalCycloneSim(assets=assets)
    sids = pd.read_parquet(paths.TC_CATALOGUE)["sid"].tolist()
    impacts = [sim._track_impact(sid) for sid in sids]
    lengths = lambda arrays: np.concatenate([[0], np.cumsum([len(a) for a in arrays])])  # noqa: E731
    np.savez_compressed(
        path, sids=np.array(sids),
        point_ptr=lengths([p for p, _, _ in impacts]),
        lon=np.concatenate([p.lon.to_numpy() for p, _, _ in impacts]),
        lat=np.concatenate([p.lat.to_numpy() for p, _, _ in impacts]),
        offset_days=np.concatenate([p.offset_days.to_numpy() for p, _, _ in impacts]),
        wind_ptr=lengths([i for _, i, _ in impacts]),
        wind_idx=np.concatenate([i for _, i, _ in impacts]),
        wind=np.concatenate([w for _, _, w in impacts]),
    )


@lru_cache(maxsize=None)
def _catalogue_by_category() -> dict:
    """Tracks of the event set (historical and synthetic), per category."""
    catalogue = pd.read_parquet(paths.TC_CATALOGUE)
    return {int(c): group for c, group in catalogue.groupby("category")}


def event_day(poisson_time: float, track_day_of_year: int, jitter: float) -> int:
    """Simulation day of a cyclone event.

    The Poisson process determines the *year* of the event (``poisson_time`` is in
    days). Within that year, the event is placed on the calendar day on which the
    sampled historical track occurred, plus a uniform jitter, so that the
    seasonality of cyclones is preserved.
    """
    year_start = 365 * int(poisson_time // 365)
    return max(0, int(year_start + track_day_of_year - 1 + jitter))


class TropicalCycloneSim:
    """
        The tropical cyclone simulation allows the simulation of
        tropical cyclone paths
    """
    def __init__(
            self,
            assets: gpd.GeoDataFrame,
            asset_objects: Optional[list] = None,
            model: str = "poisson",
            random_seed: Optional[int] = None,
            rate_multipliers: Optional[dict] = None,
    ):
        """``rate_multipliers``: category -> multiplier of the annual storm rate
        (climate scenario, see ``knutson_rate_multipliers``); default no change."""
        self.random_seed=random_seed
        self.model = model
        self.tracks_by_category = _catalogue_by_category()
        self.interarrival_days = dict(mean_interarrival_days())
        for category, multiplier in (rate_multipliers or {}).items():
            if multiplier != 1.0 and category in self.interarrival_days:
                self.interarrival_days[category] /= multiplier
        self.assets = assets
        self._cent = None
        # wind fields depend on the asset locations: part of the cache key
        self._centroid_key = centroid_key(assets)
        load_track_impacts(self._centroid_key)
        self.asset_objects = asset_objects if asset_objects is not None else []
        self.event_times = []
        self.event_tracks = []  # lon, lat and days since track start of every event
        self.event_categories = []  # Saffir-Simpson category of every event (-1: depression, 0: storm)
        # winds below this (m/s) are not sent to the assets: 17.5 m/s (34 kt) is the IMD threshold of a
        # cyclonic storm, at which ports suspend operations; damage and downtime start at 25.7 m/s
        self.min_wind = 17.5


    @property
    def cent(self):
        """CLIMADA centroids of the assets (created, and CLIMADA imported, only when
        a wind field has to be computed)."""
        if self._cent is None:
            from climada.hazard import Centroids

            self._cent = Centroids.from_geodataframe(self.assets)
        return self._cent

    def _simulate_non_homogeneous_poisson(self, time_horizon: float, kernel):
        if self.random_seed:
            np.random.seed(self.random_seed)
        for cat, freq in self.interarrival_days.items():
            time = np.random.exponential(freq)
            while time < time_horizon:
                track = self.tracks_by_category[cat].sample().to_dict(orient='records')[0]
                track_time = event_day(time, track['time'].dayofyear, np.random.uniform(-10, 10))
                points, centroid_ids, wind_speeds = self._track_impact(track['sid'])
                self.event_tracks.append(points)
                self.event_times.append(track_time)
                self.event_categories.append(cat)
                if self.asset_objects:
                    for centroid_id, wind_speed in zip(centroid_ids, wind_speeds):
                        if wind_speed > self.min_wind:
                            TropicalCycloneEvent(time=track_time, wind_speed=wind_speed,
                                                 asset=self.asset_objects[int(centroid_id)]).send(kernel)
                time += np.random.exponential(freq)

    def _track_impact(self, sid):
        """Track points and the wind speed at each asset of the storm ``sid``.

        Both depend only on the track and the asset locations, so they are cached
        for all later events with the same track (in this process).
        """
        key = (self._centroid_key, sid)
        if key not in _TRACK_CACHE:
            from climada.hazard.trop_cyclone.trop_cyclone_windfields import compute_windfields_sparse

            with open(paths.require(paths.tc_track_file(sid)), 'rb') as file_name:
                track = pickle.load(file_name)
            intensities = compute_windfields_sparse(
                track,
                centroids=self.cent,
                idx_centr_filter=np.arange(self.cent.size),
                model='ER11',
                store_windfields=False)[0]
            _TRACK_CACHE[key] = (
                track_points(track)[["lon", "lat", "offset_days"]],
                np.asarray(intensities.indices),
                np.asarray(intensities.data),
            )
        return _TRACK_CACHE[key]


    def simulate(self, time_horizon: float, kernel):
        """Simulate the tcs

        Parameters
        ----------
        time_horizon : float
            The time horizon of the simulation in years
        """
        if self.model == "poisson":
            self._simulate_non_homogeneous_poisson(time_horizon, kernel)
