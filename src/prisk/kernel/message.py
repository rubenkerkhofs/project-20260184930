import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from prisk.asset import Asset


_SEQUENCE = itertools.count()


@dataclass
class Message:
    """Base class of all kernel messages.

    Messages are processed in order of ``time``. Messages with the same time are
    processed by ``PRIORITY`` (start of year, then hazards, then the end-of-day
    update), and otherwise in the order in which they were created. This makes the
    order of processing fully deterministic.
    """

    PRIORITY = 1

    def __init__(self, time: pd.Timestamp):
        self.time = time
        self.__post_init__()

    def __post_init__(self):
        self._sequence = next(_SEQUENCE)

    def send(self, kernel):
        kernel.messages.put(self)

    def _key(self):
        return (self.time, self.PRIORITY, self._sequence)

    def __lt__(self, other: "Message") -> bool:  # type: ignore
        return self._key() < other._key()

    def __gt__(self, other: "Message") -> bool:  # type: ignore
        return self._key() > other._key()


@dataclass
class FloodEvent(Message):
    time: pd.Timestamp
    depth: float
    asset: "Asset"

@dataclass
class TropicalCycloneEvent(Message):
    time: pd.Timestamp
    wind_speed: object
    asset: "Asset"

@dataclass
class StartofYearEvent(Message):
    time: pd.Timestamp
    PRIORITY = 0


@dataclass
class EndOfDayEvent(Message):
    time: pd.Timestamp
    PRIORITY = 2


@dataclass
class InsuranceDropoutEvent(Message):
    time: pd.Timestamp
    asset: "Asset"
