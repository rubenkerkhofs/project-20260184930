import dataclasses

import numpy as np


@dataclasses.dataclass
class FloodExposure:
    """
    The FloodExposure class represents the exposure of an entity to a flood event expressed
    in terms of return period and depth.
    """

    return_period: float
    depth: float

    @property
    def probability(self) -> float:
        """The probability of the flood event based on the return period"""
        return 1 / self.return_period

    @property
    def poisson_probability(self) -> float:
        """The probability of the flood event based on the return period under the poisson distribution.
        Both of the probabilities converge to the same value as the return period increases
        """
        return 1 - np.exp(-1 / self.return_period)

    def __str__(self) -> str:
        return f"FloodExposure({self.return_period}, {self.depth})"
