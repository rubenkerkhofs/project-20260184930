"""End-to-end tests of one Monte Carlo run (needs the external data, see data/README.md)."""

import numpy as np
import pytest

from prisk import paths

pytestmark = pytest.mark.skipif(
    not (paths.DISCHARGE_TIMESERIES.exists() and any(paths.TC_TRACK_DIR.glob("*.pkl"))),
    reason="external data not available (run `make data`)",
)


@pytest.fixture(scope="module")
def experiment():
    pytest.importorskip("climada")
    from prisk import experiment

    return experiment


def test_run_is_reproducible_and_complete(experiment):
    first_assets, first_firms = experiment.run(experiment.Parameters(seed=42))
    second_assets, _ = experiment.run(experiment.Parameters(seed=42))
    assert len(first_assets) == 445 and len(first_firms) > 0  # supply-chain assets only
    assert list(first_assets.columns[:4]) == ["simulation", "asset", "impact", "set-up"]
    numeric = ["impact", "replacement_costs", "business_disruption", "upstream_shocks", "downstream_shocks"]
    np.testing.assert_array_equal(first_assets[numeric].to_numpy(), second_assets[numeric].to_numpy())
    # assets can gain from demand redirected by disrupted competitors, so impacts
    # are not all negative; no asset can lose more than its whole value
    assert (first_assets.impact >= -1).all() and (first_assets.impact < 0).any()
    assert first_assets.business_disruption.sum() > 0


def test_seeds_give_different_outcomes(experiment):
    a, _ = experiment.run(experiment.Parameters(seed=1))
    b, _ = experiment.run(experiment.Parameters(seed=2))
    assert not np.array_equal(a.impact.to_numpy(), b.impact.to_numpy())


def test_adaptation_reduces_direct_losses(experiment):
    """Adaptation protects every asset with a positive 1000-year flood depth against
    floods and cyclones; assets exposed only to cyclones are not adapted."""
    baseline, _ = experiment.run(experiment.Parameters(seed=3))
    adapted, _ = experiment.run(experiment.Parameters(seed=3, adaptation="highest_exposure",
                                                      number_to_adapt=10_000))
    assert adapted.replacement_costs.sum() < baseline.replacement_costs.sum()


def test_valuation_matches_benchmarks():
    """Each asset's simulated revenue equals its benchmark revenue, and a lost day of
    output costs the contribution margin of one day of revenue."""
    from prisk.experiment import Parameters, asset_kind, build_network, valuation

    params = Parameters()
    assets, objects, _ = build_network(params)
    for row, asset in zip(assets.itertuples(), objects):
        revenue, ebitda, contribution = valuation(asset_kind(row.product), row.capacity, params)
        assert np.isclose(asset.revenue_path[0], revenue)
        assert np.isclose(asset.cash_flow_path[0], ebitda * revenue)
        assert np.isclose(asset.daily_margin_per_unit * asset.capacity.current, contribution * revenue / 365)
    # 210 MW at 68% load, 4.6 INR/kWh, 83 INR/USD
    assert np.isclose(valuation("power", 210, params)[0], 210 * 0.68 * 8760 * 1000 * 4.6 / 83)


def test_value_is_a_perpetuity_of_ebitda():
    from prisk.experiment import Parameters, build_network

    params = Parameters()
    _, objects, _ = build_network(params)
    asset = objects[0]
    r = params.discount_rate
    assert np.isclose(asset.base_value, asset.cash_flow_path[0] * (1 + r) / r)


def test_access_outage_between_thresholds():
    """Terminals and mines: no downtime below 0.3 m, a linear access outage from 7 days to the
    documented maximum up to 1.22 m, Hazus restoration times from 1.22 m (REVISION_NOTES.md section 36)."""
    from prisk.experiment import flood_curves, hazus_downtime, HAZUS_OCCUPANCY

    c = flood_curves(1.0, 900, "terminal", "hazus", 0.3, 1.22, 7.0, 50.0)
    days = c["production"]
    assert days.at[0.29] == 0
    assert days.at[0.3] == 7.0
    assert abs(days.at[0.76] - (7.0 + 43.0 * 0.46 / 0.92)) < 1e-9
    assert days.at[1.21] < 50.0
    assert days.at[1.22] == hazus_downtime(np.array([1.22]), HAZUS_OCCUPANCY["terminal"])[0]
    # without the access outage: Hazus from the threshold
    h = flood_curves(1.0, 900, "terminal", "hazus", 0.3)["production"]
    assert h.at[0.3] == hazus_downtime(np.array([0.3]), HAZUS_OCCUPANCY["terminal"])[0]


def test_no_new_damage_during_repair():
    """A second event during restoration adds only the damage beyond the damage under repair."""
    class A:
        damage_during_repair = False
    from prisk.asset.asset import Asset
    a = A()
    adj = Asset.repair_adjusted
    assert adj(a, 10.0, 0.2, 100) == 0.2
    assert adj(a, 50.0, 0.25, 100) == 0.25 - 0.2   # during repair: only the extra damage
    assert adj(a, 60.0, 0.1, 10) == 0.0            # smaller damage during repair: nothing new
    assert adj(a, 400.0, 0.2, 100) == 0.2          # after restoration: full damage
    a.damage_during_repair = True
    assert adj(a, 410.0, 0.2, 100) == 0.2


def test_pithead_target_absorbs_plant_stock_change(experiment):
    """Mines' pithead target includes the plants' planned stock change: it sums to zero over the year,
    the target keeps its minimum, and it rises where plants run their stocks down (fewer orders)."""
    from prisk import seasonality
    params = experiment.Parameters(seed=1, time_horizon=1)
    assets, objs, _ = experiment.build_network(params)
    change = experiment.plant_stock_change(objs, params)
    assert change.shape == (365,) and abs(change.sum()) < 1e-9
    old = seasonality.pithead_target_profile(params.pithead_min_days)
    new = seasonality.pithead_target_profile(params.pithead_min_days, change)
    assert np.isclose(new.min(), params.pithead_min_days)
    # mid-August to mid-September: plants' targets fall, so the pithead target falls less than before
    assert (new[244] - new[228]) > (old[244] - old[228])


def test_ranked_protection_strategies(experiment, tmp_path, monkeypatch):
    """own_loss / systemic_loss protect eligible assets in the order of their trained ranking, skipping
    assets without flood exposure; asset:<id> protects one asset (section 41)."""
    import pandas as pd
    from prisk import paths
    params = experiment.Parameters(seed=1, climate_scenario="ssp585")
    *_, links, exposure = experiment.load_tables(params)
    depth = np.maximum(exposure[1000], exposure["coastal_1000"])
    eligible = exposure.loc[depth > 0, "asset_id"].drop_duplicates().tolist()
    dry = exposure.loc[depth <= 0, "asset_id"].drop_duplicates().tolist()
    order = [dry[0], eligible[5], eligible[2], eligible[9]]
    pd.DataFrame({"asset_id": order, "score": [4.0, 3.0, 2.0, 1.0]}).to_csv(tmp_path / "ssp585_own_loss.csv", index=False)
    monkeypatch.setattr(paths, "protection_ranking", lambda scenario, strategy: tmp_path / f"{scenario}_{strategy}.csv")
    p = experiment.Parameters(seed=1, climate_scenario="ssp585", adaptation="own_loss", number_to_adapt=2)
    out = experiment.apply_adaptation(exposure.copy(), links, p)
    protected = set(out.loc[out.flood_protection >= 1e6, "asset_id"])
    assert protected == {eligible[5], eligible[2]}
    p = experiment.Parameters(seed=1, adaptation=f"asset:{eligible[3]}", number_to_adapt=1)
    out = experiment.apply_adaptation(exposure.copy(), links, p)
    assert set(out.loc[out.flood_protection >= 1e6, "asset_id"]) == {eligible[3]}
