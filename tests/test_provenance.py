"""Stale-result protection (prisk.provenance) and the configurable model constants."""

import dataclasses

import pandas as pd
import pytest
import yaml

from prisk import paths, provenance


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ASSET_RESULTS", tmp_path / "asset_results")
    monkeypatch.setattr(paths, "FIRM_RESULTS", tmp_path / "firm_results")
    monkeypatch.setattr(provenance, "_data", lambda parameters: {"input": "data"})
    return tmp_path


def _write_seed(name):
    for directory in provenance.experiment_dirs(name):
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"x": [1]}).to_parquet(directory / "1.parquet")


def test_status_follows_parameters_and_code(results, monkeypatch):
    params = {"climate_scenario": "present", "flood_protection": 5}
    assert provenance.status("exp", params) == "empty"
    provenance.write_manifest("exp", params)
    _write_seed("exp")
    assert provenance.status("exp", params) == "current"
    assert provenance.status("exp", {**params, "flood_protection": 25}) == "stale"
    monkeypatch.setattr(provenance, "code_hash", lambda: "other code")
    assert provenance.status("exp", params) == "stale"


def test_results_without_manifest_are_stale(results):
    _write_seed("legacy")
    assert provenance.status("legacy", {"climate_scenario": "present"}) == "stale"


def test_config_parameters_are_valid_run_parameters():
    """Every key of `model`, `defaults` and each experiment is a Parameters field."""
    from prisk.experiment import Parameters

    config = yaml.safe_load((paths.ROOT / "config" / "experiments.yaml").read_text())
    fields = {f.name for f in dataclasses.fields(Parameters)}
    for name in config["experiments"]:
        unknown = set(provenance.experiment_parameters(config, name)) - fields
        assert not unknown, f"{name}: unknown parameters {unknown}"
    # the configured constants are the defaults of the code
    defaults = Parameters()
    for key, value in config["model"].items():
        assert getattr(defaults, key) == value, key


@pytest.mark.skipif(not paths.DISCHARGE_TIMESERIES.exists(), reason="external data not available")
def test_model_constants_reach_the_assets():
    pytest.importorskip("climada")
    from prisk.asset import PowerPlant
    from prisk.experiment import Parameters, build_network

    _, assets, _ = build_network(Parameters(inventory_days=7, power_min_load=0.4, capacity_headroom=1.5,
                                            plant_stocks="norm"))
    assert all(a.reorder_point == 7 and a.input_inventory_desired == 7 for a in assets)
    assert all(a.capacity_factor == 0.4 for a in assets if isinstance(a, PowerPlant))
    from prisk.asset import CoalMine

    # mines with pithead stocks (base case) have their own ceiling (mine_capacity_headroom)
    assert all(a.capacity.maximum == pytest.approx(1.5 * a.capacity.current) for a in assets
               if not isinstance(a, CoalMine))
    assert all(a.capacity.maximum == pytest.approx(1.45 * a.capacity.current) for a in assets
               if isinstance(a, CoalMine))


@pytest.mark.skipif(not paths.PLANT_STOCK_TARGETS.exists(), reason="plant stock data not available")
def test_observed_plant_stocks():
    """Plants get seasonal stock targets (days at maximum capacity), lowest in September-October;
    inventory_days / 25 scales the on-site part only (target minus coal in transit; section 38)."""
    pytest.importorskip("climada")
    import numpy as np

    from prisk.asset import PowerPlant
    from prisk.experiment import Parameters, build_network

    from prisk.experiment import coal_in_transit

    def profiles(**kw):
        params = Parameters(seed=3, **kw)
        _, assets, _ = build_network(params)
        plants = [a for a in assets if isinstance(a, PowerPlant)]
        return (np.array([a.input_stock_profile for a in plants]),
                np.array([coal_in_transit(a, params) for a in plants]))

    (base, transit), (double, _) = profiles(), profiles(inventory_days=50)
    assert base.shape[1] == 365 and np.isfinite(base).all() and (base > 0).all()
    assert (transit > 0).any()
    np.testing.assert_allclose(double, 2 * np.maximum(base - transit, 0) + transit)
    october, may = base[:, 273:304].mean(1), base[:, 120:151].mean(1)
    assert (october < may).all()  # every plant is lowest after the monsoon
    uniform, _ = profiles(plant_stock_heterogeneity=False)
    assert len({tuple(np.round(r, 6)) for r in uniform}) <= 2  # one profile per group (pithead / other)


@pytest.mark.skipif(not paths.PLANT_RAIL_LAG.exists() or not paths.RAIL_ROUTES.exists(),
                    reason="rail data not available")
def test_transit_and_rail_lag():
    """Rail links take rail km / (speed x 24) days, local links none; the seasonal rail lag applies to rail
    links only and is switched off with the rail network; transit can be switched off (speed 0)."""
    pytest.importorskip("climada")
    import numpy as np

    from prisk import plant_stocks
    from prisk.experiment import Parameters, build_network

    def plants(**kw):
        _, assets, _ = build_network(Parameters(seed=2, **kw))
        return [a for a in assets if a.recipe]

    base = plants()
    leads = [(p.link_lead[s], p.link_rail[s]) for p in base for s in p.suppliers]
    assert all(d == 0 for d, rail in leads if not rail)
    assert all(d >= 1 for d, rail in leads if rail) and any(d >= 2 for d, _ in leads)
    lag = plant_stocks.rail_lag_profile()
    assert lag.min() >= 0 and lag[272] > lag[0]  # higher at the end of September than on 1 January
    assert all(p.rail_lag_profile is lag for p in base)
    assert all(p.rail_lag_profile is None for p in plants(rail_network=False))
    assert all(d == 0 for p in plants(rail_speed_kmh=0) for d in p.link_lead.values())
    assert np.isfinite(lag).all()
