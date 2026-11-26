"""A local example of a rail disruption: one flood, one basin, every route through it.

Sri Damodaram Sanjeevaiah Thermal Power Station (800 MW, Krishnapatnam, Andhra
Pradesh) gets its coal by rail from mines in Odisha and Telangana; all its routes
cross the Godavari delta. A flood there closes every line through the basin, for
this plant and for every other plant whose coal passes through it.

The timeline replays the base-case network with only that closure (no demand
noise, no other hazards, no seasons, so that the closure is the only shock), for
different coal stocks and closure lengths.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from prisk import paths

PLANT = "L100000102071"  # Sri Damodaram Sanjeevaiah Thermal Power Station
CHOKEPOINT = (81.8, 16.9)  # Godavari delta (lon, lat); the basin of the flood model containing it
FLOOD_DAY = 120
DAYS = 300


@lru_cache(maxsize=None)
def routes() -> pd.DataFrame:
    return pd.read_parquet(paths.RAIL_ROUTES)


@lru_cache(maxsize=None)
def chokepoint_basin() -> int:
    import geopandas as gpd

    from prisk.experiment import _basins

    basins = _basins()
    point = gpd.GeoSeries(gpd.points_from_xy([CHOKEPOINT[0]], [CHOKEPOINT[1]]), crs="EPSG:4326")
    hit = basins[basins.contains(point.iloc[0])]
    return int(hit.HYBAS_ID.iloc[0])


def closed_pairs(basin: int) -> set:
    """(client, supplier) pairs whose rail route crosses ``basin``."""
    r = routes()
    r = r[(r["mode"] == "rail")]
    return {(c, s) for c, s, b in r[["client", "supplier", "basins"]].itertuples(index=False) if str(basin) in b}


def affected_plants(basin: int) -> pd.DataFrame:
    """Plants with at least one supply link through ``basin``: share of their links cut."""
    r = routes()
    links = r[r.linked]
    links = links.assign(cut=[(c, s) in closed_pairs(basin) for c, s in links[["client", "supplier"]].itertuples(index=False)])
    return links.groupby("client").agg(links=("cut", "size"), cut=("cut", "sum")).query("cut > 0")


def replay(inventory_days: float = 25, closure_days: float = 10, rerouting: bool = True) -> pd.DataFrame:
    """Daily output (% of normal) of the example plant and its suppliers after the closure."""
    from prisk import experiment
    from prisk.kernel import Kernel

    settings = {} if rerouting else dict(rerouting="none", backup_radius_km=0)
    params = experiment.Parameters(seed=1, inventory_days=inventory_days, seasonal_demand=False,
                                   monsoon_mine_output=False, **settings)
    assets, objects, _ = experiment.build_network(params)
    ids = dict(zip(map(id, objects), assets["asset_id"]))
    closed = closed_pairs(chokepoint_basin())
    window = [(float(FLOOD_DAY), float(FLOOD_DAY + closure_days))]
    for a in objects:
        a.final_demand.volatility_rate = 0.0
        sources = list(a.suppliers) + [s for b in a.backup_suppliers.values() for s in b]
        a.rail_closures = {s: window for s in sources if (ids[id(a)], ids[id(s)]) in closed}
    Kernel(assets=objects, insurers=[]).run(DAYS, seed=1)
    plant = next(a for a in objects if ids[id(a)] == PLANT)
    return pd.DataFrame({"plant": 100 * np.asarray(plant.production_history) / plant.capacity.current})
