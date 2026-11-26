"""Climate scenarios: Knutson cyclone scaling and the GIRI flood depths."""

import pandas as pd
import pytest

from prisk import paths

climada = pytest.importorskip("climada")


def test_present_climate_has_no_cyclone_scaling():
    from prisk.tropical_cyclone.tc import knutson_rate_multipliers

    assert set(knutson_rate_multipliers("present", 2075).values()) == {1.0}


@pytest.mark.parametrize("scenario,forcing", [("ssp126", "2.6"), ("ssp585", "8.5")])
def test_cyclone_scaling_reproduces_knutson_changes(scenario, forcing):
    """Categories 4-5 change by the cat45 factor and categories 0-5 together by
    the cat05 factor, as in CLIMADA's apply_climate_scenario_knu."""
    import json

    from climada.hazard.tc_clim_change import get_knutson_scaling_factor

    from prisk.tropical_cyclone.tc import knutson_rate_multipliers

    rates = pd.read_csv(paths.TC_ANNUAL_RATES).set_index("category")["annual_rate"]
    baseline = tuple(json.loads(paths.TC_MANIFEST.read_text())["seasons"])
    m = knutson_rate_multipliers(scenario, 2075)
    expected = {v: get_knutson_scaling_factor(variable=v, basin="NI", baseline=baseline).loc[2075, forcing]
                for v in ("cat05", "cat45")}
    cat05 = [c for c in rates.index if 0 <= c <= 5]
    total_change = 100 * (sum(rates[c] * m[c] for c in cat05) / rates[cat05].sum() - 1)
    assert total_change == pytest.approx(expected["cat05"])
    assert 100 * (m[4] - 1) == pytest.approx(expected["cat45"]) and m[4] == m[5]
    assert m[-1] == 1.0


def test_simulator_applies_rate_multipliers():
    import geopandas as gpd

    from prisk.tropical_cyclone import TropicalCycloneSim

    assets = gpd.GeoDataFrame(geometry=gpd.points_from_xy([85.0], [20.0]), crs="EPSG:4326")
    base = TropicalCycloneSim(assets=assets)
    scaled = TropicalCycloneSim(assets=assets, rate_multipliers={4: 2.0})
    assert scaled.interarrival_days[4] == pytest.approx(base.interarrival_days[4] / 2)
    assert scaled.interarrival_days[0] == base.interarrival_days[0]


@pytest.mark.skipif(not paths.FLOOD_DEPTHS.exists(), reason="flood depths not extracted")
def test_flood_depths_cover_every_asset_and_scenario():
    from prisk.experiment import CLIMATE_SCENARIOS, flood_depths

    assets = pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name="assets")
    for scenario in CLIMATE_SCENARIOS:
        depths = flood_depths(scenario)
        assert set(depths.asset_id) == set(assets.asset_id.astype(str))
        assert (depths[[5, 10, 25, 50, 100, 200, 500, 1000]].diff(axis=1).iloc[:, 1:] >= -1e-9).all().all(), \
            "depths must not decrease with the return period"
