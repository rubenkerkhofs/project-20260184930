"""
The compiled engine (prisk.engine) must reproduce the object model exactly.

In a deterministic configuration (fixed lead times, next-day transport, no
demand noise) both engines must give bit-for-bit identical results on random
networks with floods and cyclones. With random lead times, transport times and
demand noise, both sample the same distributions from different random streams,
so their averages over many runs must agree.
"""

import numpy as np
import pandas as pd
import pytest

from prisk.asset import Capacity, CoalMine, CoalTerminal, Inventory, PowerPlant
from prisk.demand import Demand
from prisk.firm import Firm
from prisk.kernel import Kernel
from prisk.kernel.message import FloodEvent, TropicalCycloneEvent
from prisk.relationships import SupplyChainRelation

DEPTHS = np.round(np.arange(0, 10.01, 0.01), 2)
CURVE = pd.DataFrame(
    {"damage": np.minimum(DEPTHS / 5, 1), "production": np.minimum(DEPTHS * 40, 365)}, index=DEPTHS
)
OUTPUTS = ["business_disruption_path", "upstream_shocks", "downstream_shocks",
           "direct_disruptions", "replacement_cost_path", "production_history",
           "constrained_history"]


def random_network(seed, deterministic, n_mines=12, n_terminals=4, n_plants=10, days=730):
    """Coal mines -> terminals -> power plants, with random links, capacities,
    demand (some plants are under-supplied) and hazard events."""
    rng = np.random.default_rng(seed)
    volatility = 0.0 if deterministic else 0.03

    def asset(cls, product, n, capacity, final_demand=0.0):
        a = cls(
            name=f"{product}-{n}", latitude=0, longitude=0, product=product,
            flood_damage_curve=CURVE, flood_exposure=[], flood_protection=0,
            replacement_value=1e6, time_horizon=days // 365,
            capacity=Capacity(maximum=1.2 * capacity, constrained=1.2 * capacity, current=capacity),
            inventory=Inventory(maximum=1.2 * capacity, current=0, desired=0),
            final_demand=Demand(final_demand, final_demand, final_demand, volatility_rate=volatility),
        )
        Firm(name=a.name).add_asset(a, ownership=1)
        if deterministic:  # fixed lead times and next-day transport
            a._upper_bound_lead_time = a._lower_bound_lead_time
            a.production_pipeline = np.zeros(a._lower_bound_lead_time + 1)
            a._transportation_lead_time = 1
        return a

    mines = [asset(CoalMine, "coal", n, rng.uniform(500, 1500)) for n in range(n_mines)]
    terminals = [asset(CoalTerminal, "terminal coal", n, rng.uniform(800, 2000)) for n in range(n_terminals)]
    plants = [asset(PowerPlant, "power", n, c, final_demand=rng.uniform(0.6, 1.0) * c)
              for n, c in enumerate(rng.uniform(5000, 20000, n_plants))]
    for t in terminals:
        for m in rng.choice(mines, size=3, replace=False):
            SupplyChainRelation(client=t, supplier=m, product="coal", recipe_input=0.5)
    for p in plants:
        for m in rng.choice(mines, size=rng.integers(1, 3), replace=False):
            SupplyChainRelation(client=p, supplier=m, product="coal", recipe_input=0.05)
        for t in rng.choice(terminals, size=rng.integers(1, 3), replace=False):
            SupplyChainRelation(client=p, supplier=t, product="terminal coal", recipe_input=0.04)

    assets = mines + terminals + plants
    kernel = Kernel(assets=assets, insurers=[])
    for _ in range(25):
        a = assets[rng.integers(len(assets))]
        day = int(rng.integers(0, days))
        if rng.random() < 0.6:
            FloodEvent(day, float(np.round(rng.uniform(0.2, 6), 2)), a).send(kernel)
        else:
            TropicalCycloneEvent(time=day, wind_speed=float(rng.uniform(20, 90)), asset=a).send(kernel)
    return kernel, assets


@pytest.mark.parametrize("seed", range(5))
def test_engines_are_identical_in_deterministic_configuration(seed):
    reference_kernel, reference = random_network(seed, deterministic=True)
    compiled_kernel, compiled = random_network(seed, deterministic=True)
    reference_kernel.run(730, seed=1, engine="reference")
    compiled_kernel.run(730, seed=1, engine="compiled")
    total = 0.0
    for a, b in zip(reference, compiled):
        for attribute in OUTPUTS:
            np.testing.assert_array_equal(
                np.asarray(getattr(a, attribute), dtype=float),
                np.asarray(getattr(b, attribute), dtype=float),
                err_msg=f"{a.name}: {attribute}",
            )
        assert a.npv == b.npv
        total += a.total_business_disruption
    assert total > 0, "the scenario should cause disruptions"


def test_engines_agree_on_average_with_random_dynamics():
    def mean_disruption(engine, runs=30):
        totals = []
        for run in range(runs):
            kernel, assets = random_network(seed=100, deterministic=False)
            kernel.run(730, seed=run, engine=engine)
            totals.append(sum(a.total_business_disruption for a in assets))
        return np.mean(totals), np.std(totals) / np.sqrt(runs)

    reference_mean, reference_se = mean_disruption("reference")
    compiled_mean, compiled_se = mean_disruption("compiled")
    assert abs(reference_mean - compiled_mean) < 4 * np.hypot(reference_se, compiled_se) + 1e-9 * reference_mean


def test_compiled_engine_is_reproducible():
    results = []
    for _ in range(2):
        kernel, assets = random_network(seed=7, deterministic=False)
        kernel.run(730, seed=3)
        results.append([a.total_business_disruption for a in assets])
    assert results[0] == results[1]
