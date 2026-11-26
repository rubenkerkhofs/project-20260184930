"""Coal stocks at power plants from observed data (REVISION_NOTES.md section 28).

Indian plants do not hold the CEA norm all year: stocks fall through the monsoon
to a low in October and differ persistently between stations. From the CEA daily
coal stock reports (scripts/build_plant_stocks.py, 170 stations, July 2024 -
October 2026):

* every plant orders up to a seasonal target (days of normal burn), one profile
  for pithead plants and one for the others (``targets.csv``). The targets are
  calibrated (scripts/calibrate_plant_stocks.py) so that the *simulated* monthly
  median stock matches the observed one: the model draws stocks down by itself
  when mine output and dispatch are capped in the monsoon, so the observed
  levels cannot be used as targets directly;
* plants differ: every run draws each plant's persistent offset from the
  observed station offsets of its group (``station_offsets.csv``);
* a plant is a pithead plant if most of its coal comes over local links
  (conveyor, merry-go-round or road from an adjacent mine; rail-route table).
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from prisk import paths, seasonality

GROUPS = ("pithead", "other")


@lru_cache(maxsize=None)
def targets() -> pd.DataFrame:
    """Calibrated monthly targets (days of normal burn): index month 1-12, columns pithead, other."""
    t = pd.read_csv(paths.require(paths.PLANT_STOCK_TARGETS))
    return t.pivot(index="month", columns="group", values="target_days").loc[range(1, 13), list(GROUPS)]


@lru_cache(maxsize=None)
def observed() -> pd.DataFrame:
    """Observed monthly median days of stock (CEA), index month, columns pithead, other."""
    t = pd.read_csv(paths.require(paths.PLANT_STOCK_MONTHLY))
    t = t[t.group.isin(GROUPS)]
    return t.pivot(index="month", columns="group", values="days_median").loc[range(1, 13), list(GROUPS)]


@lru_cache(maxsize=None)
def offsets() -> dict:
    """Observed persistent log offsets of the stations, per group."""
    t = pd.read_csv(paths.require(paths.PLANT_STOCK_OFFSETS))
    return {g: t.loc[t.group == g, "log_offset"].to_numpy() for g in GROUPS}


@lru_cache(maxsize=None)
def pithead_plants() -> frozenset:
    """Plants (asset_id) whose links are mostly local in the rail-route table (by number of links)."""
    table = pd.read_parquet(paths.require(paths.RAIL_ROUTES), columns=["client", "supplier", "mode", "linked"])
    table = table[table.linked]
    share = table.assign(local=table["mode"].eq("local")).groupby("client").local.mean()
    return frozenset(share[share > 0.5].index)


def profile(group: str, log_offset: float = 0.0, scale: float = 1.0, monthly_targets: pd.DataFrame = None) -> np.ndarray:
    """365 daily stock targets of a plant in days of normal burn."""
    t = targets() if monthly_targets is None else monthly_targets
    return seasonality.daily(t[group].to_numpy() * np.exp(log_offset) * scale)


@lru_cache(maxsize=None)
def rail_lag_profile() -> np.ndarray:
    """365 daily values of the seasonal rail lag (days), linear between the month ends (rail_lag.csv)."""
    t = pd.read_csv(paths.require(paths.PLANT_RAIL_LAG)).set_index("month").loc[range(1, 13)]
    ends = np.cumsum(seasonality._MONTH_DAYS) - 1
    x = np.concatenate([ends - 365, ends, ends + 365])
    return np.interp(np.arange(365), x, np.tile(t.lag_days_month_end.to_numpy(), 3))


def draw_offsets(groups: list, seed: int, heterogeneity: bool = True) -> np.ndarray:
    """One persistent log offset per plant, drawn from its group's observed station offsets."""
    if not heterogeneity:
        return np.zeros(len(groups))
    rng = np.random.default_rng([int(seed), 28])
    pool = offsets()
    return np.array([rng.choice(pool[g]) for g in groups])
