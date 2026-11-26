"""Rerouting variants of the compiled engine (prisk.engine; REVISION_NOTES.md section 12).

A small deterministic network: two mines supply one power plant; mine A floods
(365 days of downtime with linear recovery). The plant holds 5 days of coal.
"""

import numpy as np
import pandas as pd
import pytest

from prisk.asset import Capacity, CoalMine, Inventory, PowerPlant
from prisk.demand import Demand
from prisk.firm import Firm
from prisk.kernel import Kernel
from prisk.kernel.message import FloodEvent
from prisk.relationships import SupplyChainRelation

DEPTHS = np.round(np.arange(0, 10.01, 0.01), 2)
CURVE = pd.DataFrame({"damage": DEPTHS * 0, "production": np.minimum(DEPTHS * 100, 365)}, index=DEPTHS)
DAYS = 730


def asset(cls, name, product, capacity, final_demand=0.0):
    a = cls(name=name, latitude=0, longitude=0, product=product, flood_damage_curve=CURVE,
            flood_exposure=[], flood_protection=0, replacement_value=1e6, time_horizon=DAYS // 365,
            capacity=Capacity(maximum=1.2 * capacity, constrained=1.2 * capacity, current=capacity),
            inventory=Inventory(maximum=1.2 * capacity, current=0, desired=0),
            final_demand=Demand(final_demand, final_demand, final_demand, volatility_rate=0.0))
    Firm(name=name).add_asset(a, ownership=1)
    a._upper_bound_lead_time = a._lower_bound_lead_time
    a.production_pipeline = np.zeros(a._lower_bound_lead_time + 1)
    a._transportation_lead_time = 1
    return a


def network(single_supplier=False, backup=False, **settings):
    mine_a = asset(CoalMine, "mine-a", "coal", 1000)
    mine_b = asset(CoalMine, "mine-b", "coal", 1000)
    spare = asset(CoalMine, "mine-spare", "coal", 1000, final_demand=1000)  # sells to final demand only
    plant = asset(PowerPlant, "plant", "power", 10000, final_demand=10000)
    plant.reorder_point = plant.input_inventory_desired = 5  # days of coal
    suppliers = [mine_a] if single_supplier else [mine_a, mine_b]
    for m in suppliers:
        SupplyChainRelation(client=plant, supplier=m, product="coal", recipe_input=0.1 / len(suppliers))
    if not single_supplier:
        mine_b.final_demand = Demand(0, 0, 0, volatility_rate=0.0)
    for a in (mine_a, mine_b, spare, plant):
        for key, value in settings.items():
            setattr(a, key, value)
    if backup:
        plant.backup_suppliers = {"coal": [spare]}
    assets = [mine_a, mine_b, spare, plant]
    kernel = Kernel(assets=assets, insurers=[])
    FloodEvent(100, 3.65, mine_a).send(kernel)  # 365 days of downtime (linear recovery)
    return kernel, {a.name: a for a in assets}


def run(**kwargs):
    kernel, assets = network(**kwargs)
    kernel.run(DAYS, seed=1)
    return assets


def test_defaults_are_the_reference_model():
    compiled, reference = run(), None
    kernel, reference = network()
    kernel.run(DAYS, seed=1, engine="reference")
    for name, a in compiled.items():
        b = reference[name]
        assert np.allclose(a.business_disruption_path, b.business_disruption_path)
        assert np.allclose(a.upstream_shocks, b.upstream_shocks)


def test_reference_engine_refuses_variants():
    kernel, _ = network(rerouting="none")
    with pytest.raises(NotImplementedError):
        kernel.run(DAYS, seed=1, engine="reference")


def test_no_rerouting_loses_more_than_rerouting():
    """With fixed shares the plant keeps ordering half its coal from the flooded
    mine; with rerouting the other mine supplies (up to its 20% headroom)."""
    fixed = run(rerouting="none")["plant"].total_upstream_shocks
    equal = run(rerouting="equal")["plant"].total_upstream_shocks
    capacity = run(rerouting="capacity")["plant"].total_upstream_shocks
    assert fixed > 0 and fixed > equal  # equal: the other mine covers the gap with its headroom
    assert capacity == pytest.approx(equal, rel=0.05)


def test_backup_supplier_after_switch_delay():
    """A single-supplier plant runs out of coal; a backup mine after 7 days of
    low stock reduces its losses, and a longer delay reduces them less."""
    none = run(single_supplier=True)["plant"].total_upstream_shocks
    fast = run(single_supplier=True, backup=True, switch_delay=7)["plant"].total_upstream_shocks
    slow = run(single_supplier=True, backup=True, switch_delay=60)["plant"].total_upstream_shocks
    assert none > slow > fast
    # without a switch delay set, backups are never used
    assert run(single_supplier=True, backup=True)["plant"].total_upstream_shocks == pytest.approx(none)


def test_backup_orders_compete_with_the_backups_own_buyers():
    assets = run(single_supplier=True, backup=True, switch_delay=7)
    spare = assets["mine-spare"]
    assert np.max(spare.production_history) > spare.capacity.current  # produces above normal for the plant


def test_surplus_outlet_removes_downstream_losses():
    """The plant floods: its mines lose their offtake unless they sell it elsewhere."""
    def mine_losses(outlet):
        kernel, assets = network(surplus_outlet=outlet)
        FloodEvent(400, 2.0, assets["plant"]).send(kernel)
        kernel.run(DAYS, seed=1)
        return assets["mine-b"].total_downstream_shocks

    losses = [mine_losses(x) for x in (0.0, 0.5, 1.0)]
    assert losses[0] > losses[1] > losses[2]
    assert abs(losses[2]) < 0.05 * losses[0]


def test_input_labels_and_backups():
    from prisk import experiment

    assert experiment.input_label("coal (Lignite, Thermal)", "mine", "grade") == "coal (Lignite, Thermal)"
    assert experiment.input_label("coal (Lignite, Thermal)", "mine", "domestic") == "coal (domestic)"
    assert experiment.input_label("terminal coal", "terminal", "domestic") == "terminal coal"
    assert experiment.input_label("terminal coal", "terminal", "full") == "coal"
    with pytest.raises(ValueError):
        experiment.input_label("coal", "mine", "free")
    d = experiment.distances_km([0.0], [0.0], [0.0, 1.0], [1.0, 0.0])
    assert np.allclose(d, 111.19, atol=0.1)


@pytest.mark.parametrize("delay", [0.3, 1.0])
def test_delayed_recovery_is_identical_in_both_engines(delay):
    def outputs(engine):
        kernel, assets = network(recovery_delay=delay)
        kernel.run(DAYS, seed=1, engine=engine)
        return {n: (np.asarray(a.production_history), a.business_disruption_path) for n, a in assets.items()}

    compiled, reference = outputs("compiled"), outputs("reference")
    for name in compiled:
        assert np.array_equal(compiled[name][0], reference[name][0])
        assert np.allclose(compiled[name][1], reference[name][1])


def test_recovery_delay_increases_lost_output():
    from prisk.shock.shock import recovery_progress

    assert recovery_progress(50, 100, 0.0) == 0.5
    assert recovery_progress(50, 100, 0.5) == 0.0
    assert recovery_progress(75, 100, 0.5) == 0.5
    assert recovery_progress(99, 100, 1.0) == 0.0 and recovery_progress(100, 100, 1.0) == 1.0
    # single supplier: the flooded mine keeps its orders, so its output follows its capacity
    lost = [run(single_supplier=True, recovery_delay=d)["mine-a"].total_direct_disruptions for d in (0.0, 0.5, 1.0)]
    assert lost[0] < lost[1] < lost[2]
    assert lost[2] > 1.5 * lost[0]  # no output until restored: about twice the lost capacity


# --- Rail closures ------------------------------------------------------------------------
def test_closed_rail_link_delays_deliveries_and_triggers_rerouting():
    """Mine A's line to the plant closes for 60 days (no flood). Under contracts the plant
    waits for mine A's coal and runs short; with a capacity split it orders from mine B."""
    def plant_loss(**settings):
        kernel, assets = network(**settings)
        kernel.messages.queue.clear()  # no flood: only the rail closure
        assets["plant"].rail_closures = {assets["mine-a"]: [(100.0, 160.0)]}
        kernel.run(DAYS, seed=1)
        return assets["plant"].total_upstream_shocks

    assert plant_loss(rerouting="none") > 0
    assert plant_loss(rerouting="capacity") < plant_loss(rerouting="none")


def test_reference_engine_refuses_rail_closures():
    kernel, assets = network()
    assets["plant"].rail_closures = {assets["mine-a"]: [(100.0, 160.0)]}
    with pytest.raises(NotImplementedError):
        kernel.run(DAYS, seed=1, engine="reference")


def test_closures_from_basin_floods(monkeypatch):
    from prisk import rail

    monkeypatch.setattr(rail, "routes", lambda: {("P", "A"): (1, 2), ("P", "B"): (3,)})
    events = pd.DataFrame({"basin": [2, 2, 3, 4], "return_period": [100, 10, 25, 500], "day": [40.5, 80.0, 90.0, 10.0]})
    closed = rail.closures([("P", "A"), ("P", "B"), ("P", "C")], events, protection=50, days=10)
    assert closed == {("P", "A"): [(40.0, 50.0)]}  # basin 2 at 100 years; 10- and 25-year floods do not close
    assert rail.closures([("P", "B")], events, protection=25, days=5) == {("P", "B"): [(90.0, 95.0)]}


def test_rail_routes_cover_the_supply_links():
    from prisk import paths

    if not paths.RAIL_ROUTES.exists():
        pytest.skip("rail routes not built (scripts/build_rail_network.py)")
    routes = pd.read_parquet(paths.RAIL_ROUTES, columns=["client", "supplier", "linked", "mode", "rail_km", "straight_km"])
    links = routes[routes.linked]
    assert len(links) == 903
    rail_links = links[links["mode"] == "rail"]
    assert rail_links.rail_km.notna().all()
    assert (rail_links.rail_km >= 0.95 * rail_links.straight_km - 30).all()  # snapping tolerance at both ends
