"""Coastal floods (prisk.coastal) and the switch without hazards."""

import numpy as np
import pytest

from prisk import coastal, paths


def test_segments_are_at_most_segment_km_across():
    from prisk.experiment import distances_km

    rng = np.random.default_rng(0)
    lat = rng.uniform(8, 23, 40)
    lon = np.where(rng.random(40) < 0.5, rng.uniform(68, 77, 40), rng.uniform(78, 88, 40))
    labels = coastal.segments(lat, lon, 200.0)
    for k in np.unique(labels):
        idx = labels == k
        assert distances_km(lat[idx], lon[idx], lat[idx], lon[idx]).max() <= 200.0 + 1e-6
        east = lon[idx] >= coastal.EAST_COAST_LON
        assert east.all() or not east.any()  # a segment never spans both seas


@pytest.mark.skipif(not paths.TC_CATALOGUE.exists(), reason="cyclone event set not available")
def test_event_rates_and_season():
    weights = coastal.month_weights()
    for w in weights.values():
        assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    rng = np.random.default_rng(1)
    ev = coastal.events(1, ["bay"], 20000, rng, [5, 10, 25, 50, 100, 200, 500, 1000])
    assert len(ev) / 20000 == pytest.approx(1 / 5, rel=0.05)  # events at least as severe as the 5-year one
    assert (ev.return_period >= 100).mean() == pytest.approx(5 / 100, rel=0.15)
    month = np.searchsorted(np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), ev.day % 365, side="right")
    assert np.bincount(month, minlength=12).argmax() in (9, 10)  # October-November in the Bay of Bengal


@pytest.mark.skipif(not coastal.COASTAL_STATISTICS.exists(), reason="coastal depths not available")
def test_coastal_exposure_and_adaptation():
    pytest.importorskip("climada")
    from prisk.experiment import Parameters, apply_adaptation, load_tables

    params = Parameters(climate_scenario="ssp585", adaptation="highest_exposure", number_to_adapt=400)
    _, _, _, links, exposure = load_tables(params)
    assert (exposure["coastal_1000"] > 0).sum() > 5
    adapted = apply_adaptation(exposure.copy(), links, params)
    coastal_only = (exposure[1000] == 0) & (exposure["coastal_1000"] > 0)
    assert (adapted.loc[coastal_only, "coastal_protection"] >= 1e6).all()  # eligible and protected
    off = load_tables(Parameters(coastal_floods=False))[4]
    assert (off[[c for c in off if str(c).startswith("coastal_")]] == 0).all().all()
