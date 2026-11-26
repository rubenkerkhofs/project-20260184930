"""Tests of the cyclone-flood coupling: calibration (prisk.flood.tc_coupling) and simulation."""

import numpy as np
import pandas as pd
import pytest
import shapely

from prisk.flood import tc_coupling

MONSOON = [6, 7, 8, 9]


def synthetic_record(true_alpha, years=60, seed=0):
    """Flood onsets with a strong monsoon season, and cyclones only in the monsoon.

    On the WINDOW_DAYS days after each cyclone, the onset probability is
    multiplied by ``true_alpha``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1950-01-01", periods=int(365.25 * years), freq="D")
    p = np.where(np.isin(dates.month, MONSOON), 0.05, 0.005)
    monsoon_days = np.flatnonzero(np.isin(dates.month, MONSOON))
    hit_days = np.sort(rng.choice(monsoon_days, size=4 * years, replace=False))
    in_window = tc_coupling.window_mask(dates, dates[hit_days])
    onsets = rng.random(len(dates)) < np.where(in_window, true_alpha * p, p)
    discharge = pd.DataFrame({"4000000001": onsets.astype(float)}, index=dates)
    hits = pd.DataFrame({"basin": 4000000001, "sid": [f"s{i}" for i in range(len(hit_days))],
                         "time": dates[hit_days]})
    return discharge, hits


@pytest.fixture
def onsets_as_given(monkeypatch):
    """Use the synthetic onset indicator directly instead of a discharge threshold."""
    monkeypatch.setattr(tc_coupling, "flood_onsets", lambda series, quantile: series.astype(bool))


def test_no_cyclone_effect_gives_alpha_one(onsets_as_given):
    discharge, hits = synthetic_record(true_alpha=1.0)
    result = tc_coupling.calibrate_alpha(discharge, hits, prior_strength=1e-9).iloc[0]
    # The seasonal confounding fools the naive ratio of the original submission ...
    assert result.naive_alpha > 2
    # ... but not the seasonally standardised estimator.
    assert result.alpha == pytest.approx(1.0, abs=0.3)


def test_true_alpha_is_recovered(onsets_as_given):
    discharge, hits = synthetic_record(true_alpha=3.0)
    result = tc_coupling.calibrate_alpha(discharge, hits, prior_strength=1e-9).iloc[0]
    assert result.alpha == pytest.approx(3.0, rel=0.2)
    assert result.n_storms == len(hits)


def test_prior_shrinks_small_samples_towards_one(onsets_as_given):
    discharge, hits = synthetic_record(true_alpha=3.0, years=3, seed=4)  # only 12 storms
    weak = tc_coupling.calibrate_alpha(discharge, hits, prior_strength=0.01).iloc[0].alpha
    strong = tc_coupling.calibrate_alpha(discharge, hits, prior_strength=5).iloc[0].alpha
    assert 1 <= strong < weak


def test_flood_onsets_count_each_run_once():
    discharge = pd.Series([0, 5, 6, 7, 0, 0, 8, 0, 0, 0] * 10, dtype=float)
    onsets = tc_coupling.flood_onsets(discharge, quantile=0.6)
    assert onsets.sum() == 20  # two runs per block of ten days, not four exceedance days


def test_basin_entries_use_the_first_point_inside():
    square = shapely.box(0, 0, 1, 1)
    index = tc_coupling.BasinIndex({7: square}, [7])
    entries = index.entries(lon=[-1, 0.5, 0.6, 2], lat=[0.5, 0.5, 0.5, 0.5], offset_days=[0, 1.5, 2.0, 3])
    assert entries == {7: 1.5}
    assert index.entries(lon=[5], lat=[5], offset_days=[0]) == {}


def test_simulated_rate_matches_target_with_cyclones(monkeypatch):
    """With alpha > 1 the background rate is lowered so that the *average* rate
    still equals the target rate of the return period."""
    pytest.importorskip("geopandas")
    from prisk import utils

    basin = 4000000001
    monkeypatch.setattr(utils, "basin_geometries", lambda: {basin: shapely.box(80, 15, 82, 17)})
    days = np.arange(1, 367)
    discharge = pd.DataFrame({str(basin): 0.3 + 3 * np.exp(-0.5 * ((days - 210) / 25) ** 2)}, index=days)
    # Historical climatology: one cyclone entry per year, on day 200
    calibration_years = 30
    hits = pd.DataFrame({"basin": basin, "sid": [f"s{i}" for i in range(calibration_years)],
                         "time": [pd.Timestamp(f"{1980 + i}-07-19") for i in range(calibration_years)]})
    coupling = {
        "alpha": pd.DataFrame({"basin": [basin], "alpha": [4.0]}),
        "tc_hits": hits,
        "meta": {"window_days": 5, "calibration_years": calibration_years},
    }
    # Simulated cyclones follow the same climatology: one per year, entering on day 200
    years = 4000
    track = pd.DataFrame({"lon": [79.0, 81.0], "lat": [16.0, 16.0], "offset_days": [0.0, 1.0]})
    np.random.seed(1)
    events = utils.non_homogenous_poisson_hawkes_events(
        discharge, base_yearly_arrival_rate=0.2, years=years,
        tc_event_times=[365 * y + 198 for y in range(years)], tc_event_tracks=[track] * years,
        return_period=5, coupling=coupling,
    )
    assert len(events) / years == pytest.approx(0.2, rel=0.05)
    cyclone_induced = events[events.hawkes]
    assert len(cyclone_induced) > 0
    assert ((cyclone_induced.day % 365 >= 199) & (cyclone_induced.day % 365 < 204)).all()
