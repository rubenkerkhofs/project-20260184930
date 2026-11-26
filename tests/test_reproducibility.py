"""
Fast tests that do not need the large external data sets.

They check that (1) every versioned input file referenced in prisk.paths is
present, and (2) a simulation is bit-for-bit reproducible for a given seed.
"""

import numpy as np
import pandas as pd
import pytest

from prisk import paths
from prisk.asset import Capacity, CoalMine, Inventory, PowerPlant
from prisk.demand import Demand
from prisk.firm import Firm
from prisk.kernel import Kernel
from prisk.kernel.message import FloodEvent
from prisk.relationships import SupplyChainRelation

VERSIONED_INPUTS = [
    paths.DAMAGE_CURVES,
    paths.HYDROBASINS,
    paths.BASIN_OUTLETS,
    paths.TC_CATALOGUE,
    paths.TC_ANNUAL_RATES,
    paths.TC_MANIFEST,
    paths.ALPHA_PARAMS_TC,
    paths.SUPPLY_CHAIN_WORKBOOK,
    paths.FLOOD_DEPTHS,
]


@pytest.mark.parametrize("path", VERSIONED_INPUTS, ids=lambda p: p.name)
def test_versioned_input_exists(path):
    assert path.exists(), f"missing input file {path}"


def _run_chain(seed: int, flood_day: int = 30, horizon: int = 120):
    """Coal mine -> power plant. The mine is flooded on ``flood_day``."""
    damage_curve = pd.DataFrame({"damage": [0.5], "production": [20]}, index=[7.0])

    def common(name):
        return dict(
            name=name, latitude=0, longitude=0, flood_damage_curve=damage_curve,
            flood_exposure=[], flood_protection=0, replacement_value=1000,
        )

    mine = CoalMine(
        **common("mine"), product="coal",
        capacity=Capacity(maximum=250, constrained=250, current=200),
        inventory=Inventory(maximum=500, current=200, desired=200),
        final_demand=Demand(0, 0, 0),
    )
    plant = PowerPlant(
        **common("plant"), product="power",
        capacity=Capacity(maximum=360, constrained=360, current=300),
        inventory=Inventory(maximum=2000, current=1000, desired=1000),
        final_demand=Demand(300, 300, 300),
    )
    for asset, firm_name in [(mine, "A"), (plant, "B")]:
        Firm(name=firm_name).add_asset(asset, ownership=1)
    SupplyChainRelation(client=plant, supplier=mine, product="coal", recipe_input=0.5)

    kernel = Kernel(assets=[mine, plant], insurers=[])
    FloodEvent(time=flood_day, depth=7.0, asset=mine).send(kernel)
    kernel.run(horizon, seed=seed)
    return mine, plant


def test_same_seed_gives_identical_results():
    first = _run_chain(seed=123)
    second = _run_chain(seed=123)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.production_history, b.production_history)
        assert a.npv == b.npv


def test_flood_disrupts_and_recovers():
    mine, _ = _run_chain(seed=1, flood_day=30)
    capacity = np.asarray(mine.constrained_history)
    # Capacity drops to zero on the flood day and recovers linearly over the
    # 20 days of downtime of the damage curve (mines have no minimum load). The
    # capacity recorded for a day is the constraint set at the end of the day before.
    assert capacity[29] == mine.capacity.maximum
    assert capacity[30] == capacity[31] == 0
    steps = np.diff(capacity[31:51])
    assert np.allclose(steps, mine.capacity.maximum / 20)
    assert capacity[51:].min() == mine.capacity.maximum
    assert np.asarray(mine.production_history)[-10:].min() > 0
    assert mine.total_replacement_costs > 0
