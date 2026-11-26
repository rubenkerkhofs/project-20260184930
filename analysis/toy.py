"""A three-mine, one-plant network that illustrates the rerouting rules.

Mines A and B supply the plant (half each); mine C is not linked and sells to
final demand. Mine A floods on day 30 (downtime 120 days). The plant holds 10
days of coal; every mine has 20% catch-up capacity. Deterministic (no demand
noise, fixed lead and transport times).
"""

import numpy as np
import pandas as pd

from prisk.asset import Capacity, CoalMine, Inventory, PowerPlant
from prisk.demand import Demand
from prisk.firm import Firm
from prisk.kernel import Kernel
from prisk.kernel.message import FloodEvent
from prisk.relationships import SupplyChainRelation

DAYS = 365
FLOOD_DAY, DOWNTIME = 30, 120
_DEPTHS = np.round(np.arange(0, 10.01, 0.01), 2)
CURVE = pd.DataFrame({"damage": 0 * _DEPTHS, "production": np.minimum(_DEPTHS * 100, 365)}, index=_DEPTHS)

RULES = {  # label -> settings of every asset (plus backups for the plant)
    "Supply contracts (no rerouting)": dict(rerouting="none"),
    "Equal split over own suppliers": dict(rerouting="equal"),
    "Split by available capacity": dict(rerouting="capacity"),
    "Plus a new supplier after 7 days": dict(rerouting="capacity", switch_delay=7, backup=True),
}


def _asset(cls, name, product, capacity, final_demand=0.0):
    a = cls(name=name, latitude=0, longitude=0, product=product, flood_damage_curve=CURVE,
            flood_exposure=[], flood_protection=0, replacement_value=1e6, time_horizon=1,
            capacity=Capacity(maximum=1.2 * capacity, constrained=1.2 * capacity, current=capacity),
            inventory=Inventory(maximum=1.2 * capacity, current=0, desired=0),
            final_demand=Demand(final_demand, final_demand, final_demand, volatility_rate=0.0))
    Firm(name=name).add_asset(a, ownership=1)
    a._upper_bound_lead_time = a._lower_bound_lead_time
    a.production_pipeline = np.zeros(a._lower_bound_lead_time + 1)
    a._transportation_lead_time = 1
    return a


def simulate(rerouting="equal", switch_delay=-1, backup=False, recovery_delay=0.0) -> pd.DataFrame:
    """Daily output of the plant and the mines, in % of normal output."""
    a = _asset(CoalMine, "Mine A (floods)", "coal", 500)
    b = _asset(CoalMine, "Mine B", "coal", 500)
    c = _asset(CoalMine, "Mine C (not linked)", "coal", 500, final_demand=500)
    plant = _asset(PowerPlant, "Plant", "power", 10000, final_demand=10000)
    plant.reorder_point = plant.input_inventory_desired = 10
    for m in (a, b):
        SupplyChainRelation(client=plant, supplier=m, product="coal", recipe_input=0.05)
    for x in (a, b, c, plant):
        x.rerouting, x.switch_delay, x.recovery_delay = rerouting, switch_delay, recovery_delay
    if backup:
        plant.backup_suppliers = {"coal": [c]}
    kernel = Kernel(assets=[a, b, c, plant], insurers=[])
    FloodEvent(FLOOD_DAY, DOWNTIME / 100, a).send(kernel)
    kernel.run(DAYS, seed=1)
    return pd.DataFrame({x.name: 100 * np.asarray(x.production_history) / x.capacity.current
                         for x in (plant, a, b, c)})


def all_rules() -> dict:
    return {label: simulate(**settings) for label, settings in RULES.items()}


def inventory_run(stock_days: float, outage_days: int = 40) -> pd.DataFrame:
    """One plant, one supplier (mine A) that stops for ``outage_days`` from day 30 and then
    restarts at once (no rerouting, no other supplier): plant output (% of normal) and its
    coal stock (days of normal burn)."""
    a = _asset(CoalMine, "Mine A (floods)", "coal", 500)
    plant = _asset(PowerPlant, "Plant", "power", 10000, final_demand=10000)
    plant.reorder_point = plant.input_inventory_desired = stock_days
    SupplyChainRelation(client=plant, supplier=a, product="coal", recipe_input=0.05)
    for x in (a, plant):
        x.rerouting, x.switch_delay, x.recovery_delay = "none", -1, 1.0
    kernel = Kernel(assets=[a, plant], insurers=[])
    FloodEvent(FLOOD_DAY, outage_days / 100, a).send(kernel)
    kernel.run(DAYS, seed=1)
    burn = sum(plant.recipe.values()) * plant.capacity.current
    return pd.DataFrame({"output": 100 * np.asarray(plant.production_history) / plant.capacity.current,
                         "stock_days": np.asarray(plant.input_stock_history) / burn})
