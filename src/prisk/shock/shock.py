"""The production shocks used in the agent-based model."""


def recovery_progress(elapsed: float, recovery_time: float, delay: float) -> float:
    """Share of the lost capacity restored ``elapsed`` days after impact
    (prisk.engine._progress computes the same)."""
    if delay <= 0.0:
        return min(max(elapsed / recovery_time, 0.0), 1.0)
    if delay >= 1.0:
        return 1.0 if elapsed >= recovery_time else 0.0
    ramp = elapsed - delay * recovery_time
    return min(max(ramp / ((1.0 - delay) * recovery_time), 0.0), 1.0)


class Shock:
    """Base class for supply-chain shocks.

    Parameters
    ----------
    time : int
        Day on which the shock occurs.
    asset : ProducingAsset
        The asset that is hit.
    size : float
        Fraction of capacity lost on impact, in (0, 1].
    recovery_time : float
        Number of days until full capacity is restored.
    """

    def __init__(self, time: int, asset, size: float, recovery_time: float = 5) -> None:
        assert 0 < size <= 1, "Shock size should be between 0 (excl.) and 1 (incl.)"
        assert recovery_time > 0, "The recovery time must be positive"
        self.asset = asset
        self.size = size
        self.time = time
        self.recovery_time = recovery_time
        self.original_capacity = asset.capacity.maximum

    @property
    def end(self) -> int:
        """First day on which the shock no longer constrains production."""
        return int(self.time + self.recovery_time)


class ProductionShock(Shock):
    """Capacity drops by ``size`` on impact, stays down for the share
    ``asset.recovery_delay`` of ``recovery_time`` (e.g. dewatering of a flooded pit)
    and then recovers linearly until ``recovery_time`` days after impact (0: linear
    from impact; 1: no output until fully restored). Capacity below the asset's
    minimum load (``capacity_factor``) is set to zero."""

    def apply(self, time):
        if time == self.time:
            self.asset.capacity.constrained *= 1 - self.size
            self.asset.production_pipeline *= 1 - self.size
            self.asset.inventory.current *= 1 - self.size
            # Also reduce the input inventories
            for input_name, input_inventory in self.asset.input_inventory.items():
                if input_inventory > 0:
                    self.asset.input_inventory[input_name] = input_inventory * (1 - self.size)

    def capacity(self, time) -> float:
        """Capacity this shock allows on day ``time``."""
        progress = recovery_progress(time - self.time, self.recovery_time,
                                     getattr(self.asset, "recovery_delay", 0.0))
        constrained = self.original_capacity * (1 - self.size * (1 - progress))
        if constrained <= self.asset.capacity_factor * self.original_capacity:
            return 0.0
        return constrained

    def recover(self, time):
        """Updates the asset's capacity for day ``time`` (see ``ProducingAsset.update_shocks``)."""
        self.asset.update_shocks(time)
