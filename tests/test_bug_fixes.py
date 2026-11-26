"""
Regression tests for the bugs fixed during the revision. Every test fails on the
code of the original submission, except the two sanity checks
`test_no_damage_below_threshold` and `test_full_protection_means_no_damage`.
"""

import numpy as np
import pandas as pd
import pytest

from prisk.asset import Capacity, CoalMine, CoalTerminal, Inventory, PowerPlant
from prisk.demand import Demand
from prisk.firm import Firm
from prisk.kernel import Kernel
from prisk.kernel.message import EndOfDayEvent, FloodEvent, StartofYearEvent
from prisk.relationships import SupplyChainRelation
from prisk.shock import ProductionShock

DAMAGE_CURVE = pd.DataFrame({"damage": [0.5], "production": [20]}, index=[7.0])


def make_asset(cls=CoalMine, product="coal", capacity=250, **kwargs):
    defaults = dict(
        name=f"{cls.__name__}-{product}", latitude=0, longitude=0,
        flood_damage_curve=DAMAGE_CURVE, flood_exposure=[], flood_protection=0,
        replacement_value=1000, product=product,
        capacity=Capacity(maximum=capacity, constrained=capacity, current=0.8 * capacity),
        inventory=Inventory(maximum=2 * capacity, current=0, desired=0),
        final_demand=Demand(0, 0, 0),
    )
    defaults.update(kwargs)
    asset = cls(**defaults)
    Firm(name=asset.name).add_asset(asset, ownership=1)
    return asset


# --- Tropical cyclone damage (Emanuel 2011) ------------------------------------------
class TestCycloneDamage:
    def damage(self, wind_speed, tc_protection=25, tc_half=50):
        asset = make_asset(tc_protection=tc_protection, tc_half=tc_half)
        asset.tc_impact(wind_speed=wind_speed, time=0)
        return asset.replacement_cost_path[0] / asset.replacement_cost

    def test_no_damage_below_threshold(self):
        assert self.damage(24.9) == 0

    def test_half_damage_at_v_half(self):
        assert self.damage(50) == pytest.approx(0.5)

    @pytest.mark.parametrize("wind_speed", [30, 55, 60, 70, 75, 90])
    def test_damage_is_a_fraction(self, wind_speed):
        # The parameters used to be swapped: damage was negative and 75 m/s divided by zero.
        assert 0 < self.damage(wind_speed) < 1

    def test_damage_increases_with_wind_speed(self):
        damages = [self.damage(v) for v in range(26, 100, 4)]
        assert np.all(np.diff(damages) > 0)

    def test_full_protection_means_no_damage(self):
        assert self.damage(90, tc_protection=1e6, tc_half=1e7) == 0


# --- Tropical cyclone timing -----------------------------------------------------------
def test_cyclone_events_keep_their_year_and_season():
    from prisk.tropical_cyclone.tc import event_day

    # A Poisson arrival in year 7, of a track that occurred on day 300 of its year
    day = event_day(poisson_time=7 * 365 + 20.3, track_day_of_year=300, jitter=0)
    assert day == 7 * 365 + 299  # used to be 20 + 300: the year was lost
    assert event_day(5.0, 1, jitter=-10) == 0  # never before the start of the simulation


# --- Flood frequency -----------------------------------------------------------------------
def test_return_period_bins_reproduce_exceedance_rates():
    from prisk.utils import return_period_bin_rates

    return_periods = [5, 10, 25, 50, 100, 200, 500, 1000]
    rates = return_period_bin_rates(return_periods)
    for rp in return_periods:
        exceedance = sum(rate for bin_rp, rate in rates.items() if bin_rp >= rp)
        assert exceedance == pytest.approx(1 / rp)
    assert sum(rates.values()) == pytest.approx(1 / 5)  # used to be 0.378


@pytest.fixture
def seasonal_discharge():
    """Two basins: one with a strong monsoon peak, one with a flat regime."""
    days = np.arange(1, 367)
    monsoon = 0.2 + 5 * np.exp(-0.5 * ((days - 200) / 20) ** 2)
    return pd.DataFrame({"4000000001": monsoon, "4000000002": np.ones(366)}, index=days)


def test_flood_simulation_has_correct_rate_and_seasonality(seasonal_discharge):
    pytest.importorskip("geopandas")
    from prisk import utils

    no_cyclones = {
        "alpha": pd.DataFrame({"basin": [4000000001, 4000000002], "alpha": [1.0, 1.0]}),
        "tc_hits": pd.DataFrame({"basin": [], "sid": [], "time": pd.to_datetime([])}),
        "meta": {"window_days": 5, "calibration_years": 30},
    }
    np.random.seed(0)
    years, rate = 4000, 0.2
    events = utils.non_homogenous_poisson_hawkes_events(
        seasonal_discharge, base_yearly_arrival_rate=rate, years=years,
        tc_event_times=[], tc_event_tracks=[], return_period=5, coupling=no_cyclones,
    )
    per_basin = events.groupby("basin").size() / years
    # Without thinning, the monsoon basin had 3.6x too many floods
    assert per_basin[4000000001] == pytest.approx(rate, rel=0.1)
    assert per_basin[4000000002] == pytest.approx(rate, rel=0.1)
    day_in_year = events[events.basin == 4000000001].day % 365
    assert ((day_in_year > 140) & (day_in_year < 260)).mean() > 0.8
    assert (events.return_period == 5).all()


# --- Valuation ---------------------------------------------------------------------------
def test_npv_of_constant_cash_flows():
    asset = make_asset(discount_rate=0.05)
    cash_flow = asset.cash_flow_path[0]
    # sum_{t>=0} CF / (1 + r)^t = CF (1 + r) / r
    assert asset.npv == pytest.approx(cash_flow * 1.05 / 0.05)
    assert asset.discount_factors[1] == pytest.approx(1 / 1.05)


def test_time_horizon_is_configurable():
    asset = make_asset(time_horizon=25)
    assert len(asset.production_path) == len(asset.replacement_cost_path) == 25


# --- Lead times and transport -------------------------------------------------------------
def test_subclass_lead_times_are_used():
    mine, terminal, plant = make_asset(CoalMine), make_asset(CoalTerminal, "terminal coal"), make_asset(PowerPlant, "power")
    assert (mine._lower_bound_lead_time, mine._upper_bound_lead_time) == (1, 3)
    assert (terminal._lower_bound_lead_time, terminal._upper_bound_lead_time) == (1, 1)
    assert (plant._lower_bound_lead_time, plant._upper_bound_lead_time) == (0, 0)
    assert mine._transportation_lead_time == 3

    mine.production_schedule = 100
    mine.produce()
    assert mine.production_pipeline[0] == 0  # output is only available after >= 1 day
    assert mine.production_pipeline.sum() == pytest.approx(100)


def test_shipments_respect_transport_time():
    supplier = make_asset(CoalMine, inventory=Inventory(maximum=1000, current=500, desired=0))
    client = make_asset(PowerPlant, "power")
    SupplyChainRelation(client=client, supplier=supplier, product="coal", recipe_input=0.5)
    supplier.add_order(client=client, product="coal", quantity=10, time=0)
    order = supplier.orders[0]
    order.time_till_delivery = 2
    before = client.input_inventory["coal"]
    supplier.affirm_need()
    assert order.fulfilled
    for day in range(3):
        client.handle_incoming_goods()
        received = client.input_inventory["coal"] - before
        assert received == (10 if day == 2 else 0), f"day {day}"
        supplier.progress()


def test_all_stale_orders_are_cancelled():
    supplier = make_asset()
    client = make_asset(PowerPlant, "power")
    for _ in range(4):
        supplier.add_order(client=client, product="coal", quantity=1, time=0)
    supplier.cancel_orders(time=10)
    assert supplier.orders == []  # removing while iterating used to keep every other order


# --- Shocks ------------------------------------------------------------------------------
class TestShocks:
    def test_overlapping_shocks_use_tightest_constraint(self):
        asset = make_asset(CoalTerminal, "terminal coal")  # capacity_factor 0: no minimum load
        long_shock = ProductionShock(time=0, asset=asset, size=1, recovery_time=100)
        short_shock = ProductionShock(time=10, asset=asset, size=0.2, recovery_time=5)
        asset.shocks = [long_shock, short_shock]
        asset.update_shocks(12)
        assert asset.capacity.constrained == pytest.approx(min(long_shock.capacity(12), short_shock.capacity(12)))
        assert asset.capacity.constrained == pytest.approx(250 * 0.12)

    def test_partial_shock_starts_at_one_minus_size(self):
        asset = make_asset(CoalTerminal, "terminal coal")
        shock = ProductionShock(time=0, asset=asset, size=0.4, recovery_time=10)
        assert shock.capacity(0) == pytest.approx(0.6 * 250)  # used to be 0
        assert shock.capacity(5) == pytest.approx(0.8 * 250)
        assert shock.capacity(10) == pytest.approx(250)

    def test_expired_shocks_are_all_removed(self):
        asset = make_asset(CoalTerminal, "terminal coal")
        asset.shocks = [ProductionShock(time=0, asset=asset, size=1, recovery_time=5) for _ in range(3)]
        asset.capacity.constrained = 0
        asset.update_shocks(5)
        assert asset.shocks == []
        assert asset.capacity.constrained == asset.capacity.maximum


# --- Kernel ------------------------------------------------------------------------------
def test_same_day_events_are_processed_in_a_fixed_order():
    asset = make_asset()
    events = [EndOfDayEvent(3), FloodEvent(time=3, depth=1.0, asset=asset), StartofYearEvent(3)]
    assert [type(e) for e in sorted(events)] == [StartofYearEvent, FloodEvent, EndOfDayEvent]
    first, second = FloodEvent(time=3, depth=1.0, asset=asset), FloodEvent(time=3, depth=2.0, asset=asset)
    assert sorted([second, first]) == [first, second]  # ties keep creation order


def test_asset_with_two_owners_is_updated_once_per_day():
    asset = make_asset(PowerPlant, "power", final_demand=Demand(100, 100, 100))
    Firm(name="second owner").add_asset(asset, ownership=0.5)
    kernel = Kernel(assets=[asset], insurers=[])
    kernel.run(time_horizon=30)
    assert len(asset.production_history) == 30  # used to be 60


# --- Production policy with lead times -------------------------------------------------------
def test_no_phantom_disruptions_without_hazards():
    """With lead times switched on, the old production rule subtracted the whole
    pipeline from demand: deliveries fell short and plants ran out of coal without
    any hazard. Without hazards there must be no business disruption at all."""
    np.random.seed(0)
    mine = make_asset(CoalMine, "coal", capacity=1200)
    terminal = make_asset(CoalTerminal, "terminal coal", capacity=1200)
    plant = make_asset(PowerPlant, "power", capacity=12000, final_demand=Demand(8000, 8000, 8000))
    SupplyChainRelation(client=terminal, supplier=mine, product="coal", recipe_input=1.0)
    SupplyChainRelation(client=plant, supplier=terminal, product="terminal coal", recipe_input=0.1)
    kernel = Kernel(assets=[mine, terminal, plant], insurers=[])
    kernel.run(time_horizon=400, seed=0)
    for asset in (mine, terminal, plant):
        assert asset.total_business_disruption == 0, asset.name
    assert min(plant.input_inventory.values()) > 0


def test_full_horizon_runs_and_books_days_in_the_right_year():
    """The day counter used to be 1-based: the last day of each year was booked in
    the next year, and the last day of the horizon raised an IndexError."""
    asset = make_asset(PowerPlant, "power", time_horizon=2, final_demand=Demand(100, 100, 100))
    kernel = Kernel(assets=[asset], insurers=[])
    FloodEvent(time=364, depth=7.0, asset=asset).send(kernel)  # last day of year 0
    kernel.run(time_horizon=2 * 365)
    assert asset.business_disruption_path[0] > 0


def test_cost_paths_are_not_truncated_to_integers():
    """The valuation paths were integer arrays: every booked amount was truncated."""
    asset = make_asset()
    for path in ("replacement_cost_path", "business_disruption_path",
                 "insurance_fair_premium_path", "insurance_adjustment_path"):
        assert np.issubdtype(getattr(asset, path).dtype, np.floating), path
    asset.record_damage(time=0, damage=0.0004)  # 0.4 on a replacement value of 1000
    assert asset.replacement_cost_path[0] == pytest.approx(0.4)
