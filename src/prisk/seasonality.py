"""Seasonal coal demand and monsoon mine output (REVISION_NOTES.md section 16).

Coal stocks at Indian power plants follow a yearly cycle: built up from January
to March, when mines push to meet their year-end targets, drawn down in the
monsoon (June to September), when open-cast pits flood and mine output falls
while demand stays high, and lowest around September and October. The model
gets this cycle from two observed monthly profiles (Ministry of Coal, see
data/raw/seasonality/README.md):

* demand: all final demand is multiplied by d(t), the monthly coal consumption
  relative to its annual mean. Final demand drives every asset's output through
  the Leontief calibration x = (I - A)^-1 f, so the normal output of every asset
  becomes x d(t): recipes and the calibration are unchanged, and the network
  stays in balance day by day.
* monsoon mine output: from June to September a mine produces at most p(t)
  times its normal output, p the monthly production relative to its annual mean
  (no spare capacity: output is limited by the weather). Outside the monsoon
  mines keep their spare capacity, which they need to restock their clients.

Monthly values are placed at mid-month and interpolated linearly (periodic) to
365 daily values; day 0 of the simulation is 1 January, as in the hazard models.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from prisk import paths

MONSOON_MONTHS = (6, 7, 8, 9)
_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_MONTH_START = np.concatenate([[0], np.cumsum(_MONTH_DAYS)[:-1]])


@lru_cache(maxsize=None)
def monthly() -> pd.DataFrame:
    """Production and consumption per calendar month (1-12), relative to the annual mean
    of each fiscal year, averaged over the fiscal years."""
    table = pd.read_csv(paths.require(paths.COAL_MONTHLY))
    for col in ("production_mt", "consumption_mt"):
        table[col] = table[col] / table.groupby("fiscal_year")[col].transform("mean")
    return table.groupby("month")[["production_mt", "consumption_mt"]].mean().rename(
        columns={"production_mt": "production", "consumption_mt": "consumption"})


def daily(monthly_values) -> np.ndarray:
    """365 daily values from 12 monthly values (January first), linear between mid-months."""
    values = np.asarray(monthly_values, dtype=float)
    mid = _MONTH_START + _MONTH_DAYS / 2
    x = np.concatenate([mid - 365, mid, mid + 365])
    return np.interp(np.arange(365) + 0.5, x, np.tile(values, 3))


@lru_cache(maxsize=None)
def demand_profile() -> np.ndarray:
    """d(t): daily factor on final demand (mean 1)."""
    d = daily(monthly().consumption.to_numpy())
    return d / d.mean()


@lru_cache(maxsize=None)
def monsoon_cap_profile() -> np.ndarray:
    """Cap on mine output, fraction of normal output: p(t) in the monsoon, none (inf) otherwise."""
    p = daily(monthly().production.to_numpy())
    month = np.searchsorted(_MONTH_START, np.arange(365), side="right")  # 1-12
    return np.where(np.isin(month, MONSOON_MONTHS), p, np.inf)


@lru_cache(maxsize=None)
def production_profile() -> np.ndarray:
    """p(t): daily coal production relative to its annual mean (mean 1)."""
    p = daily(monthly().production.to_numpy())
    return p / p.mean()


@lru_cache(maxsize=None)
def recipe_profile() -> np.ndarray:
    """Dynamic input recipes: coal per unit of generation p(t) / d(t), so that plants generate
    along consumption d(t) while the coal they take from mines follows production p(t).
    Over the year, coal taken equals coal burnt (both profiles have mean 1)."""
    return production_profile() / demand_profile()


@lru_cache(maxsize=None)
def domestic_profile() -> np.ndarray:
    """Daily domestic coal demand relative to its annual mean. The import share of consumption
    is nearly constant (18-24%, Ministry of Coal), so domestic demand follows consumption d(t)."""
    return demand_profile()


def pithead_target_profile(min_days: float, plant_stock_change: np.ndarray = None) -> np.ndarray:
    """Target of the pithead stock (days of normal output) on each day: the stock that makes
    output follow production p(t) while dispatch follows the plants' orders, i.e. domestic
    demand d(t) plus the planned change of the plants' coal stocks (``plant_stock_change``:
    365 daily changes of the plants' stock targets, as a fraction of their mean daily burn;
    REVISION_NOTES.md section 37). Built from the cumulative difference p - d - change over
    the fiscal year (April to March), shifted so that its minimum is ``min_days``."""
    gap = production_profile() - domestic_profile()
    if plant_stock_change is not None:
        gap = gap - np.asarray(plant_stock_change, dtype=float)
    april = 90  # day of the year of 1 April
    order = np.r_[april:365, 0:april]
    cumulative = np.empty(365)
    cumulative[order] = np.cumsum(gap[order])
    return cumulative - cumulative.min() + min_days


def dispatch_cap_profile(ratio: float) -> np.ndarray:
    """Cap on a mine's daily dispatch in the monsoon (June-September): ``ratio`` times p(t)
    (Coal India offtake was 1.07-1.13 times production in August-September 2023); none
    (inf) otherwise."""
    month = np.searchsorted(_MONTH_START, np.arange(365), side="right")
    return np.where(np.isin(month, MONSOON_MONTHS), ratio * production_profile(), np.inf)
