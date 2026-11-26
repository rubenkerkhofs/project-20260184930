"""Rail closures of supply links after floods (REVISION_NOTES.md section 13).

Every supply link (and backup pair) that runs on the mainline rail network has a
route (scripts/build_rail_network.py) with the river basins it crosses. A flood
of at least the rail protection standard (return period) in one of those basins
closes the route for a number of days; shipments wait until it reopens and plants
treat the supplier as unavailable when they split their orders. Local links
(pithead conveyors, merry-go-round rail, road) are never closed.
"""

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from prisk import paths


@lru_cache(maxsize=None)
def routes() -> Dict[Tuple[str, str], Tuple[int, ...]]:
    """(client asset_id, supplier asset_id) -> basins crossed by its rail route."""
    table = pd.read_parquet(paths.require(paths.RAIL_ROUTES), columns=["client", "supplier", "mode", "basins"])
    table = table[table["mode"] == "rail"]
    return {(c, s): tuple(int(b) for b in basins)
            for c, s, basins in table[["client", "supplier", "basins"]].itertuples(index=False)}


@lru_cache(maxsize=None)
def route_km() -> Dict[Tuple[str, str], Tuple[str, float, float]]:
    """(client, supplier) -> (mode, rail km, straight km) of every pair in the route table."""
    table = pd.read_parquet(paths.require(paths.RAIL_ROUTES), columns=["client", "supplier", "mode", "rail_km",
                                                                       "straight_km"])
    return {(c, s): (m, float(r) if pd.notna(r) else np.nan, float(d))
            for c, s, m, r, d in table.itertuples(index=False)}


def cyclone_closures(pairs: List[Tuple[str, str]], entries: Dict[int, List[int]],
                     days: float) -> Dict[Tuple[str, str], List[Tuple[float, float]]]:
    """Closure intervals of every pair whose route crosses a basin a cyclone enters (entries:
    basin -> days on which a cyclone of the closing category enters it)."""
    table = routes()
    out = {}
    for pair in pairs:
        days_hit = [entries[b] for b in table.get(pair, ()) if entries.get(b)]
        if days_hit:
            starts = np.unique(np.floor(np.concatenate(days_hit)))
            out[pair] = [(float(t), float(t + days)) for t in starts]
    return out


def closures(pairs: List[Tuple[str, str]], events: pd.DataFrame, protection: float,
             days: float) -> Dict[Tuple[str, str], List[Tuple[float, float]]]:
    """Closure intervals [start, end) in days of every pair whose route crosses a basin
    with a flood of return period >= ``protection`` (events: basin, return_period, day)."""
    if events.empty:
        return {}
    hit = events[events.return_period >= protection]
    by_basin = {int(b): g["day"].to_numpy(dtype=float) for b, g in hit.groupby(hit.basin.astype(int))}
    table = routes()
    out = {}
    for pair in pairs:
        days_hit = [by_basin[b] for b in table.get(pair, ()) if b in by_basin]
        if days_hit:
            starts = np.unique(np.floor(np.concatenate(days_hit)))
            out[pair] = [(float(t), float(t + days)) for t in starts]
    return out
