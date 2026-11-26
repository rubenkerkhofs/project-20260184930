from functools import cached_property
from queue import PriorityQueue
from typing import Optional

import numpy as np
from numpy import floor

from prisk.demand import ExponentialSmooting
from prisk.kernel.message import (
    EndOfDayEvent,
    FloodEvent,
    InsuranceDropoutEvent,
    StartofYearEvent,
    TropicalCycloneEvent,
)


class Kernel:
    """
    The Kernel provides the environment in which the simulations
    will take place
    """

    def __init__(self, assets, insurers):
        self.messages = PriorityQueue()
        self.internal_time = 0  # Expressed in days
        self.assets = assets
        self.insurers = insurers

    @cached_property
    def firms(self):
        firms = []
        for asset in self.assets:
            parents = asset.parents
            for parent in parents:
                f = parent.get("firm")
                firms.append(f)
        # Ensure that the order is always the same but elements are unique
        # This is important for the simulation to work correctly with a seed
        return list(dict.fromkeys(firms))

    @cached_property
    def producing_assets(self):
        """Producing assets that belong to at least one firm, each listed once (in firm
        order), so that an asset with several owners is still updated once per day."""
        assets = [
            asset
            for firm in self.firms
            for asset in getattr(firm, "producing_assets", [])
        ]
        return list(dict.fromkeys(assets))

    def run(self, time_horizon, verbose: int = 0, seed: Optional[int] = None,
            engine: str = "compiled"):
        """Run the simulation for ``time_horizon`` days.

        Parameters
        ----------
        time_horizon : int
            Number of days to simulate.
        verbose : int
            0: silent, 1: progress per year, 2: also every hazard event
            (reference engine only).
        seed : int, optional
            Seed of the random numbers drawn during the simulation.
        engine : str
            ``"compiled"`` (default) runs the daily dynamics with the compiled
            engine in ``prisk.engine``; ``"reference"`` runs the object model,
            which is the readable reference implementation (about 100x slower).
        """
        from time import time
        if seed is not None:
            np.random.seed(seed)
        if engine == "compiled":
            from prisk.engine import run_compiled

            if num_years := int(floor(time_horizon / 365)):
                for i in range(0, num_years):
                    self.messages.put(StartofYearEvent(i * 365))
            start = time()
            run_compiled(self, int(time_horizon),
                         seed if seed is not None else int(np.random.randint(2**31 - 1)))
            if verbose > 0:
                print(f"Simulated {time_horizon} days with the compiled engine "
                      f"in {time() - start:.2f} seconds")
            return
        if engine != "reference":
            raise ValueError(f"unknown engine {engine!r}")
        if not all(a.uses_default_rerouting() for a in self.producing_assets):
            raise NotImplementedError("rerouting variants, rail closures, seasonality and unequal input weights are only implemented in the compiled engine")
        latest_time = time()
        if verbose > 0:
            print("Starting simulation")
            print("-------------------")
            print("Adding End of Year events...")
        if num_years := int(floor(time_horizon / 365)):
            for i in range(0, num_years):
                self.messages.put(StartofYearEvent(i * 365))
        for i in range(0, time_horizon):
            self.messages.put(EndOfDayEvent(i))
        while not self.messages.empty() and self.internal_time < time_horizon:
            message = self.messages.get()
            self.internal_time = message.time
            if self.internal_time >= time_horizon:
                break
            if isinstance(message, FloodEvent):
                if verbose > 1:
                    print(
                        f"Flood event at day {int(floor(self.internal_time))} at {message.asset} with depth {message.depth}"
                    )
                message.asset.flood(time=message.time, depth=message.depth)
            elif isinstance(message,TropicalCycloneEvent):
                if verbose > 1:
                    print(
                        f"Tropical cyclone event at day {int(floor(self.internal_time))} at {message.asset} with wind speed {message.wind_speed}"
                    )
                message.asset.tc_impact(time=message.time, wind_speed=message.wind_speed)
            elif isinstance(message, StartofYearEvent):
                if verbose > 0:
                    year_sim_time = time() - latest_time
                    latest_time = time()
                    print(
                        f"Start of year {int(floor(self.internal_time / 365))} at day {int(floor(self.internal_time))} - {year_sim_time:.2f} seconds elapsed"
                    )
                for insurer in self.insurers:
                    insurer.collect_premiums(message.time)
            elif isinstance(message, InsuranceDropoutEvent):
                if verbose:
                    print(
                        f"Insurance dropout at year {int(floor(self.internal_time))} at {message.asset}"
                    )
                message.asset.remove_insurer()
            elif isinstance(message, EndOfDayEvent):
                assets = self.producing_assets
                for asset in assets:
                    asset.forecast_demand(algorithm=ExponentialSmooting)
                for asset in assets:
                    asset.handle_incoming_goods()
                for asset in assets:
                    asset.determine_production_schedule()
                for asset in assets:
                    asset.procure_materials()
                    asset.order_raw_materials(message.time)
                for asset in assets:
                    if not asset.has_produced:
                        asset.produce()
                for asset in assets:
                    asset.put_to_stock()
                for asset in assets:
                    asset.affirm_need()
                for asset in assets:
                    asset.update_shocks(message.time)
                for asset in assets:
                    asset.cancel_orders(time=message.time)
                for asset in assets:
                    asset.progress()

        self.internal_time = time_horizon
        if verbose > 0:
            print("-------------------")
            print("Simulation finished")
            print(f"Simulation time: {num_years} years")
