"""
One Monte Carlo run of the PRISK model for India: build the supply-chain
network, simulate tropical cyclones and floods, run the supply-chain dynamics,
and collect asset- and firm-level results.

This module is the code of ``notebooks/10_monte_carlo_run.ipynb``, moved into
the package so that runs can be executed in-process
(``scripts/run_experiments.py`` runs many seeds per worker process and loads
the inputs once). The notebook calls these functions.

Usage::

    from prisk.experiment import Parameters, run
    asset_results, firm_results = run(Parameters(seed=1234, climate_scenario="present"))
"""

import dataclasses
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from prisk import paths, seasonality

RETURN_PERIODS = [5, 10, 25, 50, 100, 200, 500, 1000]
DEFAULT_BASIN = "4060018230"  # basin assigned to assets outside the Indian basins
DISCHARGE_LAG_DAYS = 20  # floods precede the peak of the GloFAS discharge
CYCLONE_DAMAGE_THRESHOLD = 25.7  # m/s, Emanuel (2011); below it a cyclone causes no damage


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Parameters of one Monte Carlo run (see config/experiments.yaml)."""

    seed: int = 1234
    flood_protection: int = 5  # return period whose flood depth is the protection standard
    time_horizon: int = 10  # years
    climate_scenario: str = "present"  # present | ssp126 | ssp585 (GIRI flood maps, 2051-2100)
    tc_target_year: int = 2075  # year of the Knutson cyclone scaling (future scenarios only)
    tc_percentile: str = "50"  # Knutson et al. (2020) percentile: 5/10, 25, 50, 75, 90/95
    adaptation: str = "None"  # None | highest_degree | most_important_suppliers |
    #                           most_important_clients | highest_exposure | random |
    #                           own_loss | systemic_loss (trained rankings, section 41) | asset:<asset_id> |
    #                           expected_exposure | exposure_value | exposure_value_dependence (screens, section 43)
    number_to_adapt: int = 0  # assets with a positive 1000-year flood depth that are protected
    # Screens (section 43): weight of supply-chain dependence in exposure_value_dependence, and a budget in
    # USD bn of replacement value (> 0: protection costs proportional to value; assets ranked by score per USD
    # and added while they fit the budget; number_to_adapt is then ignored)
    dependence_weight: float = 1.0
    protection_budget_bn: float = 0.0
    experiment_name: str = "base"
    iteration: int = 0

    # Model constants (see the `model` block of config/experiments.yaml)
    inventory_days: float = 25  # input inventory target and reorder point, days of input
    # Plant coal stocks (REVISION_NOTES.md section 28; prisk.plant_stocks): "observed" = seasonal targets
    # calibrated to the CEA daily coal stock reports (pithead / other plants), each plant with a persistent
    # offset drawn from the observed station offsets; inventory_days / 25 scales them (5 days -> 0.2x,
    # 50 days -> 2x). "norm" = the constant CEA norm of `inventory_days` days at full load (as before).
    plant_stocks: str = "observed"
    plant_stock_heterogeneity: bool = True
    power_min_load: float = 0.55  # technical minimum load of coal power plants
    capacity_headroom: float = 1.2  # maximum capacity relative to stable production
    recipe: float = 0.1  # input per unit of output on every supply-chain link (input_weights="uniform")
    # Input weights (REVISION_NOTES.md section 16), from physical coal flows: plants' coal need
    # (MW x load factor x specific coal consumption), suppliers' output (mines: capacity x
    # utilisation; terminals: throughput).
    # "full": the modelled network is the whole market: every supplier sells its whole output to
    #   its modelled clients, split by the clients' coal need; a plant's coal mix is what its
    #   suppliers deliver (`full_network_shipments`);
    # "open": each plant's need split over its suppliers by output, never above a supplier's
    #   output; the rest of a supplier's output goes to buyers outside the network;
    # "uniform" (submitted): `recipe` split equally over a plant's suppliers, with supplier
    #   output raised to whatever the network needs (Leontief calibration).
    input_weights: str = "full"
    specific_coal_consumption: float = 0.68  # t / MWh, CEA average of domestic coal plants (2021-22)
    small_production_offset: float = 10  # added to workbook production values below 10
    production_scale: float = 100  # multiplies workbook production values
    flood_downtime_scale: float = 1.0  # multiplies the flood downtime curve (days)
    flood_downtime_max_days: float = 900  # caps the flood downtime curve (days; HAZUS maximum 900)
    # Downtime after a flood (REVISION_NOTES.md section 17): "hazus" = restoration time of the
    # Hazus flood model by depth and occupancy (FEMA 2022, Tables 6-7 and 6-11; occupancy from SIC:
    # power plants SIC 49 and terminals SIC 44 -> COM4, coal mines SIC 12 -> IND4); every asset keeps
    # running below a functionality threshold (REVISION_NOTES.md section 35): power plants 1.22 m above
    # protection, the FEMA (2013) depth at which the switchgear (0.91 m above grade) is submerged; terminals
    # and mines 0.3 m, the depth at which roads, sidings and haul routes become impassable (Pregnolato et al.
    # 2017, Transportation Research Part D 55, 67-81: "a road is assumed to be impassable only when the
    # limit of 30 cm is reached").
    # "submitted" = the downtime curve of the submitted paper (365 days from 1.05 m).
    downtime_curve: str = "hazus"
    power_functionality_threshold: float = 1.22  # m above protection (FEMA 2013: 121.9 cm)
    terminal_functionality_threshold: float = 0.3  # m above protection (Pregnolato et al. 2017)
    mine_functionality_threshold: float = 0.3
    # Access outage (REVISION_NOTES.md section 36): terminals and mines between their threshold (0.3 m) and the
    # electrical-failure depth (1.22 m) are cut off (roads, sidings, conveyors) rather than destroyed: downtime
    # rises linearly from `access_outage_min_days` to the documented maximum (ports: Krishnapatnam 2015, about
    # 50 days; mines: Dipka 2019, about a month); from 1.22 m the Hazus restoration times. 0 = Hazus from the
    # threshold (robustness).
    access_outage_upper: float = 1.22
    access_outage_min_days: float = 7.0
    terminal_access_outage_max_days: float = 50.0
    mine_access_outage_max_days: float = 30.0
    # No new capital damage while an asset is being restored (REVISION_NOTES.md section 36): a flood or cyclone
    # that hits an asset still down after an earlier event adds damage only beyond the damage under repair.
    damage_during_repair: bool = False
    tc_coupling: str = "alpha_params_tc.xlsx"  # cyclone-flood calibration, relative to data/processed
    # Flood depth at an asset (REVISION_NOTES.md sections 25 and 35; scripts/extract_flood_depths.py): legacy =
    # maximum of the GIRI pixels within 0.01 degrees (Kerkhofs et al. 2025, as submitted; the statistic
    # provided by the climate scientist). Alternatives (robustness): mean_1000 (mean within 1 km, dry pixels
    # count as 0), mean_500, mean_250, pixel, max_<r>, p75_<r>, median_<r>.
    flood_depth_statistic: str = "legacy"
    # Coastal floods (storm surge, extreme sea levels; prisk.coastal, REVISION_NOTES.md section 32): Aqueduct
    # coastal inundation maps, same depth statistic; events per coastal segment (at most `coastal_segment_km`
    # across), timed by the cyclone season of the sea
    coastal_floods: bool = True
    # false: no floods, cyclones or coastal floods (REVISION_NOTES.md section 32): the losses of normal years
    # (monsoon shortages of coal), reported as their own component of the loss
    hazards: bool = True
    coastal_segment_km: float = 200.0

    # Valuation (see `valuation` and the `valuation` block of config/experiments.yaml).
    # Revenue of each asset from its GEM capacity and Indian sector benchmarks (FY2023-24);
    # value = discounted operating cash flow (EBITDA); a day of lost output loses the
    # contribution margin (revenue minus avoided variable costs).
    discount_rate: float = 0.10  # nominal, INR; cash flows are not escalated
    inr_per_usd: float = 83.0
    power_load_factor: float = 0.68  # national coal PLF
    power_tariff: float = 4.6  # INR / kWh, average realised tariff (fixed + energy charge)
    power_ebitda_margin: float = 0.27
    power_contribution_margin: float = 0.40  # fuel (energy charge) is avoided
    mine_utilisation: float = 0.51  # national output / modelled mine capacity
    coal_price: float = 1540.0  # INR / t, notified (FSA) price
    mine_ebitda_margin: float = 0.30
    mine_contribution_margin: float = 0.60
    terminal_throughput: float = 7.0  # Mt / year (GEM: capacity unknown; median 10 Mtpa, 70% use)
    terminal_tariff: float = 187.0  # INR / t, coal handling charge
    terminal_ebitda_margin: float = 0.55
    terminal_contribution_margin: float = 0.80
    # Replacement values (capital damage = damage fraction x replacement value)
    power_capex: float = 8.34  # INR crore / MW (National Electricity Plan, 2021-22 prices)
    mine_capex: float = 244.0  # INR crore / (Mt / year) (CIL sanctions: 32 projects, 193 Mt/yr)
    #                            terminals keep the workbook value (no capacities)

    # Counterfactual without propagation: no supply-chain links, every asset sells its
    # whole output to final demand, so it only suffers its own hazard shocks.
    supply_chain_links: bool = True
    # Simulate only the clients and suppliers of supply-chain links (the portfolio of the paper)
    supply_chain_only: bool = True
    # Alternative networks (prisk.network; referee 2.1): observed | rewired / rewired_coarse (degree-,
    # grade- and distance-band-preserving swaps) | drop / add (`network_fraction` of the links
    # removed / added) | hub (hypothetical: supply concentrated in hubs drawn regardless of size; section 43).
    # Each run uses draw `seed % network_draws` of the ensemble; the assets do not change.
    network_variant: str = "observed"
    network_fraction: float = 0.25
    network_draws: int = 100

    # Substitution and rerouting of inputs (REVISION_NOTES.md section 12). The defaults are the
    # base case (most realistic rules for India); the submitted rules: grade, equal, 0 km, outlet 0.
    input_substitution: str = "domestic"  # grade: the GEM coal labels are separate inputs (each needed);
    #                                   domestic: all domestic coal is one input, imports separate;
    #                                   full: all coal (domestic and imported) is one input
    rerouting: str = "capacity"  # none: supply contracts, each supplier delivers at most its share;
    #                           equal: equal split over the suppliers that are not disrupted;
    #                           capacity: split by each supplier's available capacity
    backup_radius_km: float = 1000.0  # > 0: unlinked mines/terminals within this distance can be used
    backup_count: int = 5  # nearest backups per plant and input
    switch_delay: int = 14  # days of low input stock before the backups are used
    switch_threshold: float = 0.5  # low stock: below this share of the desired input stock
    # low stock is measured on site: against the target minus the expected coal in transit (section 39;
    # False = against the whole target, which counts coal on order and in transit)
    switch_on_site: bool = True
    backup_transport_days: int = 3  # extra delivery time of backup orders
    surplus_outlet: float = 0.5  # share of the offtake lost to a disrupted client that is sold elsewhere
    # Mines and terminals: extra output when a restocking client catches up counts as a gain
    # (as submitted). False: the coal has been replaced by other supply in the meantime.
    catch_up_credit: bool = False

    # Recovery after a hazard: share of the downtime without output before capacity
    # recovers linearly (0: linear from impact; 1: no output until fully restored).
    # Power plants also have no output below their minimum load (55%).
    mine_recovery_delay: float = 0.5  # flooded pits are dewatered first (Queensland 2010-11)
    # power plants and terminals: no output until restored (HAZUS flood model: income is lost
    # for the whole restoration time; Prairie Creek, Iowa, 2008: units back one by one after months)
    power_recovery_delay: float = 1.0
    terminal_recovery_delay: float = 1.0

    # Rail network (REVISION_NOTES.md section 13): floods of at least `rail_flood_protection`
    # (return period, years) in a basin crossed by a link's rail route close it for
    # `rail_closure_days`; shipments wait and plants reroute (scripts/build_rail_network.py)
    rail_network: bool = True  # base case (REVISION_NOTES.md section 19)
    rail_flood_protection: int = 50
    rail_closure_days: float = 10.0
    # Cyclones (REVISION_NOTES.md section 22): routes through a basin a cyclone of at least
    # `rail_cyclone_category` enters close for `rail_cyclone_closure_days` (Fani 2019: most cancelled
    # trains back within about 2 days of landfall); ports close for `port_cyclone_closure_days` when
    # the wind at the port reaches 17.5 m/s (IMD cyclonic storm; Hudhud, Biparjoy: 4-5 days)
    rail_cyclone_closures: bool = True
    # Transit of coal (REVISION_NOTES.md section 29): rail links take rail km / (speed x 24 h) days (rounded
    # up; Indian Railways average freight speed 2024-25: 23.8 km/h); local links (pithead conveyor,
    # merry-go-round) none; 0 = no transit time (as before). With the rail network on, rail links also carry
    # the seasonal rail lag (rail congestion: receipts of rail-fed vs pithead plants in the CEA reports).
    rail_speed_kmh: float = 23.8
    rail_congestion: bool = True
    rail_cyclone_category: int = 1
    rail_cyclone_closure_days: float = 3.0
    port_cyclone_closure_days: float = 4.0
    # Multiplies the cyclone damage fraction (Emanuel 2011). 1 = the curve as published; the case study of Hudhud
    # 2014 at Simhadri (REVISION_NOTES.md sections 42-43) points to about 0.03 for power plants.
    tc_damage_scale: float = 1.0

    # Seasonality (REVISION_NOTES.md section 16, prisk.seasonality): final demand follows the
    # monthly coal consumption profile; in the monsoon (June-September) mine output is capped
    # at the monthly production profile (Ministry of Coal, FY2022-23 and FY2023-24)
    seasonal_demand: bool = True
    monsoon_mine_output: bool = True
    # Dynamic input recipes (REVISION_NOTES.md section 21): plants' coal per unit of generation
    # follows p(t)/d(t), so that plants generate along consumption and mines produce along
    # production (Ministry of Coal); mines' normal output follows p(t)
    dynamic_recipes: bool = False
    # Pithead stocks (REVISION_NOTES.md section 21): mines produce to sales plus a seasonal pithead
    # stock target (cumulative production minus domestic demand, Ministry of Coal; minimum
    # `pithead_min_days` days of output, about Coal India's August level), can produce up to
    # `mine_capacity_headroom` times normal (the March peak is 1.43), and dispatch at most
    # `monsoon_dispatch_ratio` x p(t) of normal output per day in June-September (Coal India
    # offtake / production, August-September 2023: 1.13 and 1.07)
    pithead_stocks: bool = True  # base case (REVISION_NOTES.md section 21)
    pithead_min_days: float = 35.0
    mine_capacity_headroom: float = 1.45
    monsoon_dispatch_ratio: float = 1.10
    pithead_max_days: float = 120.0
    # the pithead target also absorbs the planned change of the plants' coal stocks (section 37):
    # when plants run their stocks down (August-October) they order less, and mines put the
    # difference into pithead stock instead of cutting output below the Ministry of Coal profile
    pithead_target_plant_stocks: bool = True


# ----------------------------------------------------------------------------
# Inputs (read once per process)
# ----------------------------------------------------------------------------
CLIMATE_SCENARIOS = ("present", "ssp126", "ssp585")


@lru_cache(maxsize=None)
def _workbook() -> Dict[str, pd.DataFrame]:
    return pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name=None)


@lru_cache(maxsize=None)
@lru_cache(maxsize=None)
def _depth_statistics() -> pd.DataFrame:
    return pd.read_parquet(paths.require(paths.FLOOD_DEPTH_STATISTICS))


@lru_cache(maxsize=None)
def _flood_depths(scenario: str, statistic: str) -> pd.DataFrame:
    stats = _depth_statistics()
    if statistic not in set(stats.statistic):
        raise ValueError(f"unknown flood_depth_statistic {statistic!r}; use one of {sorted(set(stats.statistic))}")
    table = stats[(stats.scenario == scenario) & (stats.statistic == statistic)].pivot_table(
        index="asset_id", columns="return_period", values="value")
    table.columns = [int(c) for c in table.columns]
    # one row per workbook asset row (as in flood_depths.csv)
    ids = _workbook()["assets"]["asset_id"].astype(str)
    return table.reindex(ids.values).rename_axis("asset_id").reset_index()


def flood_depths(scenario: str, statistic: str = "mean_1000") -> pd.DataFrame:
    """Flood depth (m) per asset and return period in ``scenario`` (GIRI maps, depth ``statistic``;
    scripts/extract_flood_depths.py)."""
    if scenario not in CLIMATE_SCENARIOS:
        raise ValueError(f"unknown climate scenario {scenario!r}; use one of {CLIMATE_SCENARIOS}")
    return _flood_depths(scenario, statistic).copy()


@lru_cache(maxsize=None)
def discharge_climatology() -> pd.DataFrame:
    """Mean daily discharge per basin by day of the year, shifted by the discharge lag."""
    discharge = pd.read_csv(paths.require(paths.DISCHARGE_TIMESERIES))
    discharge.set_index("time", inplace=True, drop=True)
    discharge.index = pd.to_datetime(discharge.index) - pd.Timedelta(days=DISCHARGE_LAG_DAYS)
    discharge.loc[:, "dayinyear"] = discharge.index.dayofyear
    return discharge.groupby("dayinyear").mean()


@lru_cache(maxsize=None)
def _basins():
    import geopandas as gpd

    basins = gpd.read_file(paths.HYDROBASINS)
    country_basins = pd.read_csv(paths.BASIN_OUTLETS).HYBAS_ID.to_list()
    return basins[basins.HYBAS_ID.isin(country_basins)][["HYBAS_ID", "geometry"]]


@lru_cache(maxsize=None)
def flood_model(tc_coupling: str = "alpha_params_tc.xlsx"):
    """Basin flood model with the calibrated cyclone coupling (built once per file)."""
    from prisk.utils import FloodModel, load_tc_coupling

    return FloodModel(discharge_climatology(), load_tc_coupling(paths.require(paths.PROCESSED / tc_coupling)))


@lru_cache(maxsize=None)
def _damage_curves() -> pd.DataFrame:
    from prisk.utils import flood_damage_curves

    return flood_damage_curves()[["production", "damage"]]


# Hazus flood model, maximum restoration time (days) by depth above the first floor (ft):
# (upper bound of the depth bin in m, days). FEMA (2022), Hazus Flood Model Technical Manual 5.1,
# Table 6-7 (COM4) and Table 6-11 (IND4); occupancy classes from SIC codes (FEMA 2017, Hazus
# Tsunami Model Technical Guidance, Table 3.6): SIC 49 electric services and SIC 44 water
# transportation -> COM4; SIC 12 coal mining -> IND4.
FT = 0.3048
HAZUS_RESTORATION = {
    "COM4": [(4 * FT, 480), (8 * FT, 630), (12 * FT, 720), (np.inf, 900)],
    "IND4": [(4 * FT, 540), (8 * FT, 690), (12 * FT, 780), (np.inf, 900)],
}
HAZUS_OCCUPANCY = {"power": "COM4", "terminal": "COM4", "mine": "IND4"}


def hazus_downtime(depth: np.ndarray, occupancy: str) -> np.ndarray:
    """Days of downtime by depth above protection (m): 0 without water, else the Hazus bin."""
    depth = np.asarray(depth, dtype=float)
    days = np.zeros_like(depth)
    lower = 0.0
    for upper, d in HAZUS_RESTORATION[occupancy]:
        days[(depth > lower + 1e-9) & (depth <= upper + 1e-9)] = d
        lower = upper
    return days


@lru_cache(maxsize=None)
def flood_curves(downtime_scale: float = 1.0, downtime_max_days: float = 900, kind: str = "power",
                 downtime_curve: str = "submitted", functionality_threshold: float = 0.0,
                 access_upper: float = 0.0, access_min_days: float = 0.0,
                 access_max_days: float = 0.0) -> pd.DataFrame:
    """Flood damage fraction and downtime (days, column ``production``) by depth, for an asset
    type, with the downtime scaled and capped (defaults: the submitted curve as published).
    With ``access_max_days`` > 0 (Hazus curve), depths from the functionality threshold up to
    ``access_upper`` give an access outage rising linearly from ``access_min_days`` to
    ``access_max_days`` instead of the Hazus restoration time."""
    curves = _damage_curves().copy()
    if downtime_curve == "hazus":
        depth = curves.index.to_numpy(dtype=float)
        days = hazus_downtime(depth, HAZUS_OCCUPANCY[kind])
        if functionality_threshold > 0:
            days[depth < functionality_threshold - 1e-9] = 0.0
        if access_max_days > 0 and access_upper > functionality_threshold:
            band = (depth >= functionality_threshold - 1e-9) & (depth < access_upper - 1e-9)
            days[band] = access_min_days + (access_max_days - access_min_days) * (
                (depth[band] - functionality_threshold) / (access_upper - functionality_threshold))
        curves.loc[:, "production"] = days
    elif downtime_curve != "submitted":
        raise ValueError(f"unknown downtime_curve {downtime_curve!r}")
    curves.loc[:, "production"] = np.minimum(curves["production"] * downtime_scale, downtime_max_days)
    return curves


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
def _first_index(series: pd.Series) -> dict:
    """Value -> first row label at which it occurs (as ``df[df.col == v].index[0]``)."""
    mapping = {}
    for label, value in series.items():
        mapping.setdefault(value, label)
    return mapping


def load_tables(params: Parameters):
    """Assets, firms, ownership, supply chain and flood exposure for the scenario,
    with the production calibration of the paper (notebook cells 5-10)."""
    book = _workbook()
    assets = book["assets"].copy()
    firms = book["firms"].copy()
    ownership = book["ownership"].copy()
    supply_chain = book["supply chain"].copy()
    flood_exposure = flood_depths(params.climate_scenario, params.flood_depth_statistic)

    # The protection standard is the flood depth of the given return period in
    # the *present* climate.
    protection = flood_depths("present", params.flood_depth_statistic).set_index("asset_id")[params.flood_protection].to_dict()
    flood_exposure.loc[:, "flood_protection"] = flood_exposure["asset_id"].map(protection)
    # Emanuel (2011) wind damage function: threshold 25.7 m/s, half damage at 74.7 m/s
    flood_exposure.loc[:, "tc_protection"] = CYCLONE_DAMAGE_THRESHOLD
    flood_exposure.loc[:, "tc_half"] = 74.7
    add_coastal_exposure(flood_exposure, params)
    assets.loc[:, "capacity"] = assets["production"]  # GEM capacity (MW or Mt / year), before calibration
    kind = assets["product"].map(asset_kind)
    capex = kind.map({"power": params.power_capex, "mine": params.mine_capex})
    benchmark = assets["capacity"] * capex * 1e7 / params.inr_per_usd  # crore = 1e7
    assets.loc[:, "replacement_value"] = benchmark.where(capex.notna(), assets["replacement_value"])
    supply_chain.drop_duplicates(subset=["client", "supplier"], keep="first", inplace=True)
    if not np.allclose(supply_chain["recipe"], 0.1):
        raise ValueError("the supply-chain workbook has recipes other than 0.1; "
                         "the `recipe` parameter would override them")
    supply_chain.loc[:, "recipe"] = params.recipe

    if params.supply_chain_only:
        # only clients and suppliers of supply-chain links: the other assets have no links,
        # do not enter the portfolio and would only cost simulation time
        members = set(supply_chain["client"]) | set(supply_chain["supplier"])
        assets = assets[assets["asset_id"].isin(members)].reset_index(drop=True)
        flood_exposure = flood_exposure[flood_exposure["asset_id"].isin(members)].reset_index(drop=True)
        ownership = ownership[ownership["asset_id"].isin(members)].reset_index(drop=True)

    if params.network_variant != "observed":
        if not params.supply_chain_only:
            raise ValueError("alternative networks keep the portfolio of the observed network: "
                             "set supply_chain_only")
        supply_chain = alternative_network(supply_chain, assets, params.network_variant,
                                           params.network_fraction, params.seed % params.network_draws)

    small = assets.production < 10
    assets.loc[small, "production"] = assets.loc[small, "production"] + params.small_production_offset
    assets.loc[:, "production"] = assets.loc[:, "production"] * params.production_scale

    if params.input_weights in ("full", "open"):
        supply_chain = physical_input_weights(assets, supply_chain, params)
        assets.loc[:, "final_demand"] = _final_demand(assets, supply_chain)
        return assets, firms, ownership, supply_chain, flood_exposure
    if params.input_weights != "uniform":
        raise ValueError(f"unknown input_weights {params.input_weights!r}")

    # Each client's recipe is split equally over its suppliers
    merged = pd.merge(supply_chain, assets[["asset_id", "production", "name"]], left_on="client",
                      right_on="asset_id", how="left", suffixes=("", "_client"))
    merged = pd.merge(merged, assets[["asset_id", "production", "name"]], left_on="supplier",
                      right_on="asset_id", how="left", suffixes=("", "_supplier"))
    n_suppliers = merged.groupby(["client"]).agg({"production_supplier": "count"}).reset_index()
    merged = pd.merge(merged, n_suppliers, on=["client"], how="left", suffixes=("", "_total"))
    merged.loc[:, "ratio"] = 1 / merged["production_supplier_total"]
    merged.loc[:, "recipe"] = merged["recipe"] * merged["ratio"]
    supply_chain = merged[["client", "supplier", "product", "recipe"]].copy()

    # Two-step Leontief calibration of final demand and production
    position = _first_index(assets["asset_id"])
    supplier_idx = supply_chain["supplier"].map(position).to_numpy()
    client_idx = supply_chain["client"].map(position).to_numpy()
    n = len(assets)
    A = np.zeros((n, n))
    for s, c, r in zip(supplier_idx, client_idx, supply_chain["recipe"].to_numpy()):
        A[s, c] = r
    final_demand = (np.eye(n) - A) @ assets["production"].values
    assets.loc[:, "final_demand"] = pd.Series(final_demand, index=assets.index).apply(lambda x: max(0, x))
    output = np.linalg.solve(np.eye(n) - A, assets["final_demand"].values)
    assets.loc[:, "production"] = pd.Series(output, index=assets.index).apply(lambda x: max(0, x))
    return assets, firms, ownership, supply_chain, flood_exposure


_NETWORKS: Dict[tuple, pd.DataFrame] = {}


def alternative_network(links: pd.DataFrame, assets: pd.DataFrame, variant: str, fraction: float,
                        draw: int) -> pd.DataFrame:
    """Draw of an ensemble of alternative networks (prisk.network), cached per process."""
    from prisk import network

    key = (variant, fraction, draw)
    if key not in _NETWORKS:
        _NETWORKS[key] = network.perturb(links, assets, variant, fraction, draw)
    return _NETWORKS[key].copy()


def physical_output(assets: pd.DataFrame, params: "Parameters") -> pd.Series:
    """Annual coal flow of each asset (t / year): coal burnt by plants, coal produced by mines
    and handled by terminals."""
    kind = assets["product"].map(asset_kind)
    return pd.Series(np.select(
        [kind.eq("power"), kind.eq("mine"), kind.eq("terminal")],
        [assets["capacity"] * params.power_load_factor * 8760 * params.specific_coal_consumption,
         assets["capacity"] * params.mine_utilisation * 1e6,
         params.terminal_throughput * 1e6]), index=assets.index)


def allocate_shipments(need: Dict[str, float], output: Dict[str, float], links: pd.DataFrame,
                       iterations: int = 100) -> pd.Series:
    """Annual shipments (t) on each link (client, supplier): every client's need is split over
    its suppliers in proportion to their remaining output; a supplier whose clients ask for more
    than its output is scaled down, and the clients turn to their other suppliers."""
    pairs = list(zip(links["client"], links["supplier"]))
    shipped = dict.fromkeys(pairs, 0.0)
    remaining_need = dict(need)
    remaining_out = {s: output[s] for _, s in pairs}
    for _ in range(iterations):
        asks = {}
        for c, group in links.groupby("client")["supplier"]:
            weights = np.array([remaining_out[s] for s in group])
            if remaining_need.get(c, 0.0) <= 1e-6 or weights.sum() <= 1e-6:
                continue
            for s, w in zip(group, weights):
                asks[(c, s)] = remaining_need[c] * w / weights.sum()
        if not asks:
            break
        demand = Counter()
        for (c, s), q in asks.items():
            demand[s] += q
        for (c, s), q in asks.items():
            q *= min(1.0, remaining_out[s] / demand[s]) if demand[s] > 0 else 0.0
            shipped[(c, s)] += q
            remaining_need[c] -= q
        for s in demand:
            remaining_out[s] = max(remaining_out[s] - min(demand[s], remaining_out[s]), 0.0)
    return pd.Series(shipped)


SUPPLIER_UNIT_TONNES = 100.0


def full_network_shipments(need: Dict[str, float], output: Dict[str, float], links: pd.DataFrame) -> pd.Series:
    """Annual flows (t) on each link (client, supplier) if the modelled network is the whole
    market: every supplier sells its whole output to its modelled clients, split in proportion
    to the clients' coal need. A plant's coal mix is what its suppliers deliver."""
    client_need = links["client"].map(need)
    share = client_need / client_need.groupby(links["supplier"]).transform("sum")
    flow = share * links["supplier"].map(output)
    return pd.Series(flow.to_numpy(), index=pd.MultiIndex.from_arrays([links["client"], links["supplier"]]))


def physical_input_weights(assets: pd.DataFrame, supply_chain: pd.DataFrame, params: "Parameters") -> pd.DataFrame:
    """Recipes (supplier units per unit of client output, in the model's production units) from
    physical coal flows (`allocate_shipments`)."""
    flow = physical_output(assets, params)
    by_id = dict(zip(assets["asset_id"], flow))
    # Suppliers' output in model units proportional to tonnes (1 unit = SUPPLIER_UNIT_TONNES), so
    # that coal from different suppliers adds up in a plant's stock; plants keep their units
    # (MW x production_scale). Only the units change: values come from the unit price.
    supplier = assets["product"].map(asset_kind).ne("power")
    assets.loc[supplier, "production"] = flow[supplier] / SUPPLIER_UNIT_TONNES
    units = dict(zip(assets["asset_id"], assets["production"]))  # model units of annual output
    links = supply_chain[["client", "supplier", "product"]].reset_index(drop=True)
    clients = links["client"].unique()
    if params.input_weights == "full":
        shipped = full_network_shipments({c: by_id[c] for c in clients}, by_id, links)
    else:
        shipped = allocate_shipments({c: by_id[c] for c in clients}, by_id, links)
    tonnes = np.array([shipped[(c, s)] for c, s in zip(links["client"], links["supplier"])])
    # tonnes of the supplier's output -> its model units, per model unit of the client's output
    links["recipe"] = [t / by_id[s] * units[s] / units[c]
                       for t, c, s in zip(tonnes, links["client"], links["supplier"])]
    links["tonnes"] = tonnes
    return links[links["recipe"] > 0].reset_index(drop=True)


def _final_demand(assets: pd.DataFrame, supply_chain: pd.DataFrame) -> pd.Series:
    """Output minus deliveries to the network's clients (>= 0 with physical weights)."""
    position = _first_index(assets["asset_id"])
    production = assets["production"].to_numpy()
    deliveries = np.zeros(len(assets))
    for c, s, r in supply_chain[["client", "supplier", "recipe"]].itertuples(index=False):
        deliveries[position[s]] += r * production[position[c]]
    return pd.Series(np.maximum(production - deliveries, 0.0), index=assets.index)


def asset_kind(product: str) -> str:
    """power | terminal | mine ("terminal coal" also contains "coal")."""
    if "power" in product:
        return "power"
    if "terminal coal" in product:
        return "terminal"
    if "coal" in product:
        return "mine"
    raise ValueError(f"unknown product {product!r}")


INPUT_SUBSTITUTION = ("grade", "domestic", "full")


def input_label(product: str, kind: str, substitution: str) -> str:
    """Product label of a supplier's output; suppliers with the same label are
    substitutes, different labels are complementary inputs of a plant."""
    if substitution not in INPUT_SUBSTITUTION:
        raise ValueError(f"unknown input_substitution {substitution!r}; use one of {INPUT_SUBSTITUTION}")
    if substitution == "full" and kind in ("mine", "terminal"):
        return "coal"
    if substitution == "domestic" and kind == "mine":
        return "coal (domestic)"
    return product


def distances_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distances between two sets of points (matrix)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2[None] - lat1[:, None]) / 2) ** 2
         + np.cos(lat1[:, None]) * np.cos(lat2[None]) * np.sin((lon2[None] - lon1[:, None]) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def set_plant_stocks(stock_plants: List, params: Parameters) -> None:
    """Seasonal input stock targets of the plants from observed stocks (prisk.plant_stocks), in days of
    input at maximum capacity; set before the supply links, which fill the initial stocks."""
    from prisk import plant_stocks

    pithead = plant_stocks.pithead_plants()
    groups = ["pithead" if asset_id in pithead else "other" for _, asset_id in stock_plants]
    offsets = plant_stocks.draw_offsets(groups, params.seed, params.plant_stock_heterogeneity)
    for (asset, _), group, offset in zip(stock_plants, groups, offsets):
        # the observed (calibrated) targets; `inventory_days` scales their on-site part later
        # (scale_plant_stocks), once the transit times are known
        days = plant_stocks.profile(group, offset) / params.capacity_headroom
        asset.input_stock_profile = days
        asset.input_inventory_desired = asset.reorder_point = float(days[0])


def coal_in_transit(plant, params: Parameters) -> np.ndarray:
    """Expected coal on the way to a plant on each day of the year, in days of input at maximum
    capacity: the recipe-weighted transit days of its supply links plus, on rail links, the seasonal
    rail lag. Plants order up to a target that counts coal on order and in transit, so this part of
    the target is never on site."""
    weights = {s: r for s, r in plant._supplier_recipes.items() if r > 0}
    total = sum(weights.values())
    if not total or not plant.link_lead:
        return np.zeros(365)
    lead = sum(plant.link_lead.get(s, 0) * r for s, r in weights.items()) / total
    rail_share = sum(r for s, r in weights.items() if plant.link_rail.get(s, False)) / total
    lag = plant.rail_lag_profile if plant.rail_lag_profile is not None else np.zeros(365)
    return (lead + rail_share * np.asarray(lag, dtype=float)) / params.capacity_headroom


def scale_plant_stocks(asset_objects: List, params: Parameters) -> None:
    """Scale the on-site part of the plants' stock targets by ``inventory_days / 25`` (section 38):
    target = (observed target - coal in transit) x scale + coal in transit. Coal in transit does not
    change with the stock a plant chooses to hold. No change at the base scale."""
    from prisk.asset import PowerPlant

    scale = params.inventory_days / 25.0
    if scale == 1.0:
        return
    for plant in asset_objects:
        if not isinstance(plant, PowerPlant) or plant.input_stock_profile is None:
            continue
        old = float(plant.input_inventory_desired)
        transit = coal_in_transit(plant, params)
        days = np.maximum(plant.input_stock_profile - transit, 0.0) * scale + transit
        plant.input_stock_profile = days
        plant.input_inventory_desired = plant.reorder_point = float(days[0])
        if old > 0:  # initial stocks (filled by the supply links at the old target)
            for product in plant.input_inventory:
                plant.input_inventory[product] *= days[0] / old


def plant_stock_change(asset_objects: List, params: Parameters):
    """Daily change of the plants' coal stock targets, summed over the plants, as a fraction of their
    mean daily burn (365 values, summing to zero); None if no plant has a seasonal target."""
    from prisk.asset import PowerPlant

    plants = [a for a in asset_objects if isinstance(a, PowerPlant) and a.recipe
              and a.input_stock_profile is not None]
    if not plants:
        return None
    burn = np.array([sum(a.recipe.values()) * a.capacity.current for a in plants])
    # input_stock_profile: days of input at maximum capacity (capacity_headroom x normal)
    days = np.array([a.input_stock_profile for a in plants]) * params.capacity_headroom
    stock = burn @ days / burn.sum()  # days of mean burn
    return np.roll(stock, -1) - stock


def set_transit(assets: pd.DataFrame, asset_objects: List, params: Parameters) -> None:
    """Base transit days and rail flag of every link and backup of the plants, and their rail lag."""
    from prisk import plant_stocks, rail

    asset_id = {id(a): i for a, i in zip(asset_objects, assets["asset_id"])}
    table = rail.route_km()
    lag = plant_stocks.rail_lag_profile() if params.rail_network and params.rail_congestion else None
    for plant in asset_objects:
        if not plant.recipe:
            continue
        sources = list(plant.suppliers)
        for backups in plant.backup_suppliers.values():
            sources.extend(s for s in backups if s not in sources)
        if not sources:
            continue
        for s in sources:
            mode, rail_km, straight_km = table.get((asset_id[id(plant)], asset_id[id(s)]),
                                                   ("rail", np.nan, np.nan))
            if np.isnan(rail_km):  # pair without a route (beyond the backup radius): straight line x 1.3
                rail_km = 1.3 * (straight_km if not np.isnan(straight_km) else float(
                    distances_km([plant.latitude], [plant.longitude], [s.latitude], [s.longitude])[0, 0]))
            on_rail = mode == "rail"
            days = int(np.ceil(rail_km / (params.rail_speed_kmh * 24))) if on_rail and params.rail_speed_kmh > 0 else 0
            plant.link_lead[s] = days
            plant.link_rail[s] = on_rail
        if lag is not None:
            plant.rail_lag_profile = lag


def assign_backups(asset_objects: List, params: Parameters) -> None:
    """Backup suppliers: for every plant and input, the ``backup_count`` nearest
    producing suppliers of that input within ``backup_radius_km`` it is not linked to."""
    clients = [a for a in asset_objects if a.recipe]
    candidates = [a for a in asset_objects if not a.recipe and a.capacity.current > 0 and a.product != "power"]
    if not clients or not candidates:
        return
    d = distances_km([a.latitude for a in clients], [a.longitude for a in clients],
                     [a.latitude for a in candidates], [a.longitude for a in candidates])
    products = np.array([a.product for a in candidates])
    for row, client in zip(d, clients):
        own = set(map(id, client.suppliers))
        client.backup_suppliers = {}
        for product in client.recipe:
            ok = (products == product) & (row <= params.backup_radius_km)
            order = [n for n in np.argsort(row, kind="stable") if ok[n] and id(candidates[n]) not in own]
            backups = [candidates[n] for n in order[: params.backup_count]]
            if backups:
                client.backup_suppliers[product] = backups


def valuation(kind: str, capacity: float, params: Parameters) -> Tuple[float, float, float]:
    """Annual revenue (USD), EBITDA margin and contribution margin of an asset.

    power:    capacity (MW) x load factor x 8760 h x tariff
    mine:     capacity (Mt / year) x utilisation x coal price
    terminal: throughput x handling charge (the workbook has no terminal capacities)
    """
    if kind == "power":
        revenue = capacity * params.power_load_factor * 8760 * 1000 * params.power_tariff
        return revenue / params.inr_per_usd, params.power_ebitda_margin, params.power_contribution_margin
    if kind == "mine":
        revenue = capacity * 1e6 * params.mine_utilisation * params.coal_price
        return revenue / params.inr_per_usd, params.mine_ebitda_margin, params.mine_contribution_margin
    if kind == "terminal":
        revenue = params.terminal_throughput * 1e6 * params.terminal_tariff
        return revenue / params.inr_per_usd, params.terminal_ebitda_margin, params.terminal_contribution_margin
    raise ValueError(f"unknown asset kind {kind!r}")


RANKED_STRATEGIES = ("own_loss", "systemic_loss")
SCREEN_STRATEGIES = ("expected_exposure", "exposure_value", "exposure_value_dependence")


def supply_chain_dependence(supply_chain: pd.DataFrame, value: pd.Series) -> pd.Series:
    """Value of the partners that rely on each asset (section 43): for a supplier, the value of its clients
    times the share of their coal it delivers; for a client, the value of its suppliers times the share of
    their output it takes. Weights are the physical coal flows (``tonnes``), or equal shares without them."""
    lk = supply_chain[["client", "supplier"]].copy()
    lk["tonnes"] = supply_chain["tonnes"].to_numpy() if "tonnes" in supply_chain else 1.0
    lk = lk[lk.tonnes > 0]
    into = lk.groupby("client").tonnes.transform("sum")
    out = lk.groupby("supplier").tonnes.transform("sum")
    downstream = pd.Series(lk.client.map(value).fillna(0).to_numpy() * (lk.tonnes / into).to_numpy(),
                           index=lk.supplier.to_numpy()).groupby(level=0).sum()
    upstream = pd.Series(lk.supplier.map(value).fillna(0).to_numpy() * (lk.tonnes / out).to_numpy(),
                         index=lk.client.to_numpy()).groupby(level=0).sum()
    return downstream.add(upstream, fill_value=0).reindex(value.index).fillna(0)


def screen_scores(flood_exposure: pd.DataFrame, supply_chain: pd.DataFrame, assets: pd.DataFrame,
                  params: "Parameters") -> pd.Series:
    """Protection screens from hazard, asset and network data (section 43), per asset_id. Expected exposure:
    expected flood depth above the current protection (river and coastal, rate-weighted over the return-period
    bins). exposure_value: times replacement value. exposure_value_dependence: times value plus
    ``dependence_weight`` x supply-chain dependence. With a value budget, the score is divided by value (benefit
    per USD of protection cost)."""
    from prisk.utils import return_period_bin_rates

    x = flood_exposure.drop_duplicates("asset_id").set_index("asset_id")
    rates = return_period_bin_rates(RETURN_PERIODS)
    exposure = sum(r * np.maximum(0, x[t] - x["flood_protection"]) for t, r in rates.items())
    exposure = exposure + sum(r * np.maximum(0, x[f"coastal_{t}"] - x["coastal_protection"])
                              for t, r in rates.items() if f"coastal_{t}" in x)
    value = assets.drop_duplicates("asset_id").set_index("asset_id")["replacement_value"].reindex(x.index).fillna(0)
    if params.adaptation == "expected_exposure":
        score = exposure
    elif params.adaptation == "exposure_value":
        score = exposure * value
    else:
        score = exposure * (value + params.dependence_weight * supply_chain_dependence(supply_chain, value))
    if params.protection_budget_bn > 0:
        score = score / value.where(value > 0)
    return score.fillna(0)


def apply_adaptation(flood_exposure: pd.DataFrame, supply_chain: pd.DataFrame,
                     params: Parameters, assets: pd.DataFrame = None) -> pd.DataFrame:
    """Give full flood and cyclone protection to ``number_to_adapt`` assets with a
    positive 1000-year flood depth, selected by the ``adaptation`` strategy
    (notebook cell 14). Assets exposed only to cyclones are not eligible: their
    direct losses are about 1% of the total (REVISION_NOTES.md, item 4)."""
    np.random.seed(params.seed)
    adaptation, number = params.adaptation, params.number_to_adapt
    if adaptation == "None":
        return flood_exposure
    # flood-exposed: a positive 1000-year river or coastal depth; exposure ranked by the larger of the two
    exposure_1000 = np.maximum(flood_exposure[1000], flood_exposure["coastal_1000"])
    flooded = exposure_1000 > 0
    eligible = set(flood_exposure.loc[flooded, "asset_id"])

    def protect(asset_id):
        rows = flood_exposure.asset_id == asset_id
        flood_exposure.loc[rows, "flood_protection"] = 1e6
        flood_exposure.loc[rows, "coastal_protection"] = 1e6
        flood_exposure.loc[rows, "tc_protection"] = 1e6
        flood_exposure.loc[rows, "tc_half"] = 1e7

    def adapt_in_order(candidates):
        if params.protection_budget_bn > 0:  # cost proportional to value: add assets while they fit the budget
            value = assets.drop_duplicates("asset_id").set_index("asset_id")["replacement_value"]
            used, budget = 0.0, params.protection_budget_bn * 1e9
            for asset_id in candidates:
                if asset_id in eligible and used + value.get(asset_id, 0.0) <= budget:
                    protect(asset_id)
                    used += value.get(asset_id, 0.0)
            return
        adapted = 0
        for asset_id in candidates:
            if adapted >= number:
                break
            if asset_id in eligible:
                protect(asset_id)
                adapted += 1

    if adaptation == "highest_degree":
        shuffled = supply_chain.client.values.tolist() + supply_chain.supplier.values.tolist()
        np.random.shuffle(shuffled)
        adapt_in_order([x[0] for x in Counter(shuffled).most_common()])
    elif adaptation == "most_important_suppliers":
        adapt_in_order([x[0] for x in Counter(supply_chain.supplier.values.tolist()).most_common()])
    elif adaptation == "most_important_clients":
        adapt_in_order([x[0] for x in Counter(supply_chain.client.values.tolist()).most_common()])
    elif adaptation == "highest_exposure":
        order = flood_exposure.assign(_exposure=exposure_1000).sort_values(
            by="_exposure", ascending=False, kind="stable")["asset_id"]
        adapt_in_order(list(order))
    elif adaptation == "random" and params.protection_budget_bn > 0:
        adapt_in_order(list(np.random.permutation(sorted(eligible))))
    elif adaptation == "random":
        candidates = flood_exposure.loc[flooded, "asset_id"].values
        for asset_id in np.random.choice(candidates, size=min(number, len(candidates)), replace=False):
            protect(asset_id)
    elif adaptation in SCREEN_STRATEGIES:
        if assets is None:
            raise ValueError(f"adaptation {adaptation!r} needs the asset table")
        score = screen_scores(flood_exposure, supply_chain, assets, params)
        adapt_in_order(list(score.sort_values(ascending=False, kind="stable").index))
    elif adaptation in RANKED_STRATEGIES:
        # rankings trained on the base model (section 41): own_loss = the asset's expected own loss without
        # supply-chain links; systemic_loss = the reduction of the portfolio loss when only this asset is
        # protected (spillovers included); both on training seeds disjoint from the evaluation seeds
        ranking = pd.read_csv(paths.require(paths.protection_ranking(params.climate_scenario, adaptation)))
        ranking["asset_id"] = ranking.asset_id.astype(flood_exposure.asset_id.dtype)
        adapt_in_order(ranking.sort_values("score", ascending=False, kind="stable").asset_id.tolist())
    elif adaptation.startswith("asset:"):  # one asset only (the training runs of systemic_loss)
        target = adaptation.split(":", 1)[1]
        protect(type(flood_exposure.asset_id.iloc[0])(target))
    elif adaptation != "None":
        raise ValueError(f"unknown adaptation strategy {adaptation!r}")
    return flood_exposure


def build_network(params: Parameters):
    """Asset and firm objects, ownership and supply-chain links (notebook cells 16-24)."""
    from prisk.asset import Capacity, CoalMine, CoalTerminal, Inventory, PowerPlant, ProducingAsset
    from prisk.demand import Demand
    from prisk.firm import Firm
    from prisk.flood import FloodExposure
    from prisk.relationships import SupplyChainRelation

    np.random.seed(params.seed)
    assets, firms, ownership, supply_chain, flood_exposure = load_tables(params)
    flood_exposure = apply_adaptation(flood_exposure, supply_chain, params, assets)
    thresholds = {"power": params.power_functionality_threshold, "mine": params.mine_functionality_threshold,
                  "terminal": params.terminal_functionality_threshold}
    access = {"power": 0.0, "mine": params.mine_access_outage_max_days,
              "terminal": params.terminal_access_outage_max_days}
    curves = {kind: flood_curves(params.flood_downtime_scale, params.flood_downtime_max_days, kind,
                                 params.downtime_curve, thresholds[kind], params.access_outage_upper,
                                 params.access_outage_min_days, access[kind])
              for kind in ("power", "mine", "terminal")}

    asset_floods = pd.merge(assets, flood_exposure, on="asset_id", how="left")
    ProducingAsset.plants.clear()  # class-level registry: would otherwise grow with every run
    asset_objects = []
    stock_plants = []  # (plant, asset_id) with observed stock profiles
    for row in asset_floods.to_dict("records"):
        kind = asset_kind(row["product"])
        cls = {"power": PowerPlant, "terminal": CoalTerminal, "mine": CoalMine}[kind]
        production = row["production"]
        # The simulation's production units are arbitrary (scaled workbook values);
        # the unit price converts them to the asset's real annual revenue.
        revenue, ebitda_margin, contribution_margin = valuation(kind, row["capacity"], params)
        unit_price = revenue / (production * 24 * 365) if production > 0 else 0.0
        demand = row["final_demand"] if params.supply_chain_links else production
        asset_objects.append(cls(
            name=row["name"], product=input_label(row["product"], kind, params.input_substitution),
            latitude=row["latitude"], longitude=row["longitude"],
            capacity=Capacity(current=production, constrained=production * params.capacity_headroom,
                              maximum=production * params.capacity_headroom),
            inventory=Inventory(current=0, desired=0, maximum=production * params.capacity_headroom),
            flood_damage_curve=curves[kind],
            flood_exposure=[FloodExposure(return_period=rp, depth=row[rp]) for rp in RETURN_PERIODS],
            replacement_value=row["replacement_value"],
            unit_price=unit_price, margin=ebitda_margin, disruption_margin=contribution_margin,
            discount_rate=params.discount_rate,
            flood_protection=row["flood_protection"],
            tc_protection=row["tc_protection"], tc_half=row["tc_half"],
            time_horizon=params.time_horizon,
            final_demand=Demand(initial=demand, current=demand, constrained=demand),
        ))
        asset = asset_objects[-1]
        asset.coastal_depths = {rp: row[f"coastal_{rp}"] for rp in RETURN_PERIODS}
        asset.damage_during_repair = params.damage_during_repair
        asset.coastal_protection = row["coastal_protection"]
        asset.reorder_point = params.inventory_days
        asset.input_inventory_desired = params.inventory_days
        if cls is PowerPlant:
            asset.capacity_factor = params.power_min_load
            if params.plant_stocks == "observed":
                stock_plants.append((asset, row["asset_id"]))
            elif params.plant_stocks != "norm":
                raise ValueError(f"unknown plant_stocks {params.plant_stocks!r}; use observed or norm")

    if stock_plants:
        set_plant_stocks(stock_plants, params)

    firm_objects = [Firm(name=name) for name in firms["name"]]
    ownership = ownership.drop_duplicates(subset=["asset_id"], keep="first")
    firm_position = _first_index(firms["firm_id"])
    asset_position = _first_index(assets["asset_id"])
    for firm_id, asset_id, share in ownership[["firm_id", "asset_id", "share"]].itertuples(index=False):
        firm_objects[firm_position[firm_id]].add_asset(asset_objects[asset_position[asset_id]], ownership=share)

    asset_map = {a.name: a for a in asset_objects}
    name_of = {asset_id: assets.at[label, "name"] for asset_id, label in asset_position.items()}
    # class-level registry: would otherwise grow with every run in the same process
    SupplyChainRelation.relations.clear()
    links = supply_chain if params.supply_chain_links else supply_chain.iloc[:0]
    for client, supplier, recipe in links[["client", "supplier", "recipe"]].itertuples(index=False):
        supplier = asset_map[name_of[supplier]]
        SupplyChainRelation(client=asset_map[name_of[client]], supplier=supplier,
                            recipe_input=recipe, product=supplier.product)
    if params.rerouting not in ("none", "equal", "capacity"):
        raise ValueError(f"unknown rerouting {params.rerouting!r}")
    for asset in asset_objects:
        asset.rerouting = params.rerouting
        asset.switch_threshold = params.switch_threshold
        asset.backup_transport_days = params.backup_transport_days
        asset.surplus_outlet = params.surplus_outlet
        asset.recovery_delay = {CoalMine: params.mine_recovery_delay, PowerPlant: params.power_recovery_delay,
                                CoalTerminal: params.terminal_recovery_delay}[type(asset)]
        if isinstance(asset, CoalTerminal):
            asset.cyclone_closure_days = params.port_cyclone_closure_days
        asset.tc_damage_scale = params.tc_damage_scale
        asset.switch_delay = params.switch_delay if params.backup_radius_km > 0 else -1
        if not params.catch_up_credit and isinstance(asset, (CoalMine, CoalTerminal)):
            asset.credit_catch_up = False
        if params.seasonal_demand:
            asset.demand_profile = seasonality.demand_profile()
        if params.monsoon_mine_output and isinstance(asset, CoalMine):
            asset.output_cap_profile = seasonality.monsoon_cap_profile()
        if params.dynamic_recipes:
            if isinstance(asset, PowerPlant):
                asset.recipe_profile = seasonality.recipe_profile()
            elif isinstance(asset, CoalMine):
                asset.demand_profile = seasonality.production_profile()
    if params.backup_radius_km > 0:
        assign_backups(asset_objects, params)
    if params.supply_chain_links:
        set_transit(assets, asset_objects, params)
    scale_plant_stocks(asset_objects, params)
    if params.switch_on_site:
        for plant in asset_objects:
            if isinstance(plant, PowerPlant) and plant.input_stock_profile is not None:
                plant.transit_profile = np.minimum(coal_in_transit(plant, params), plant.input_stock_profile)
    # pithead stocks (section 21), after the plants' final stock targets (section 37)
    stock_change = plant_stock_change(asset_objects, params) if params.pithead_target_plant_stocks else None
    for asset in asset_objects:
        if params.pithead_stocks and isinstance(asset, CoalMine):
            normal = asset.capacity.current
            asset.capacity.maximum = asset.capacity.constrained = normal * params.mine_capacity_headroom
            target = seasonality.pithead_target_profile(params.pithead_min_days, stock_change)
            asset.stock_target_profile = target
            asset.dispatch_cap_profile = seasonality.dispatch_cap_profile(params.monsoon_dispatch_ratio)
            asset.demand_profile = seasonality.production_profile()
            asset.inventory = Inventory(maximum=normal * params.pithead_max_days, desired=normal * target[0],
                                        current=normal * target[0])

    basins = _basins()
    import geopandas as gpd

    geo = gpd.GeoDataFrame(assets, geometry=gpd.points_from_xy(assets.longitude, assets.latitude), crs="EPSG:4326")
    joined = geo.sjoin(basins, how="left")
    basin = joined.HYBAS_ID.apply(lambda x: str(int(x)) if not pd.isnull(x) else pd.NA).astype(object)
    assets["basin"] = basin.fillna(DEFAULT_BASIN)
    return assets, asset_objects, firm_objects


# ----------------------------------------------------------------------------
# Hazards and simulation
# ----------------------------------------------------------------------------
def add_coastal_exposure(flood_exposure: pd.DataFrame, params: Parameters) -> None:
    """Coastal depths of the scenario (columns coastal_<rp>), the coastal protection (present-day depth at
    the protection return period); zero without coastal floods (coastal_1000 is the 1000-year depth)."""
    from prisk import coastal

    ids = flood_exposure["asset_id"]
    if params.coastal_floods:
        scen = coastal.depths(params.climate_scenario, params.flood_depth_statistic)
        present = coastal.depths("present", params.flood_depth_statistic)
        for rp in RETURN_PERIODS:
            flood_exposure.loc[:, f"coastal_{rp}"] = ids.map(scen[rp]).fillna(0.0).to_numpy()
        flood_exposure.loc[:, "coastal_protection"] = ids.map(present[params.flood_protection]).fillna(0.0).to_numpy()
    else:
        for rp in RETURN_PERIODS:
            flood_exposure.loc[:, f"coastal_{rp}"] = 0.0
        flood_exposure.loc[:, "coastal_protection"] = 0.0


def send_coastal_events(kernel, assets: pd.DataFrame, asset_objects: List, params: Parameters) -> None:
    """Coastal floods (prisk.coastal): Poisson events per coastal segment and return-period bin; each floods
    the segment's assets with their depth at that return period, above their coastal protection."""
    from prisk import coastal
    from prisk.kernel.message import FloodEvent

    exposed = [n for n, a in enumerate(asset_objects) if a.coastal_depths and max(a.coastal_depths.values()) > 0]
    if not exposed:
        return
    lat = np.array([asset_objects[n].latitude for n in exposed])
    lon = np.array([asset_objects[n].longitude for n in exposed])
    label = coastal.segments(lat, lon, params.coastal_segment_km)
    n_seg = int(label.max()) + 1
    seas = ["bay"] * n_seg
    for k, lo in zip(label, lon):
        seas[k] = "bay" if lo >= coastal.EAST_COAST_LON else "arabian"
    rng = np.random.default_rng([int(params.seed), 32])
    ev = coastal.events(n_seg, seas, int(params.time_horizon), rng, RETURN_PERIODS)
    members = {k: [exposed[i] for i in np.flatnonzero(label == k)] for k in range(n_seg)}
    for seg, rp, day in ev.itertuples(index=False):
        for n in members[seg]:
            a = asset_objects[n]
            excess = a.coastal_depths[rp] - a.coastal_protection
            if excess > 0 and a.flood_protection < 1e6:
                FloodEvent(day, a.flood_protection + excess, a).send(kernel=kernel)


def send_flood_events(kernel, assets: pd.DataFrame, asset_objects: List, events: pd.DataFrame) -> None:
    """Send every simulated basin flood to the assets in that basin, as FloodEvents
    with the asset's flood depth for the event's return period.

    Events are created per asset (in asset order), per return period and per day;
    this order decides the processing order of floods that hit the same asset on
    the same day (it is the order of the original simulator, so results are
    unchanged).
    """
    from prisk.kernel.message import FloodEvent

    if events.empty:
        return
    days = {key: group["day"].to_numpy() for key, group in
            events.assign(basin=events.basin.astype(int)).groupby(["basin", "return_period"], sort=False)}
    for asset, basin in zip(asset_objects, assets["basin"].astype(int)):
        for exposure in asset.flood_exposure:
            for day in days.get((basin, exposure.return_period), ()):
                FloodEvent(day, exposure.depth, asset).send(kernel=kernel)


def set_rail_closures(assets: pd.DataFrame, asset_objects: List, events: pd.DataFrame, params: Parameters,
                      cyclone_entries: Dict = None) -> None:
    """Closure intervals of the rail routes of every plant's suppliers and backups: after floods
    and, if given (basin -> entry days of closing cyclones), after cyclones."""
    from prisk.rail import closures, cyclone_closures

    asset_id = {id(a): i for a, i in zip(asset_objects, assets["asset_id"])}
    links = []
    for plant in asset_objects:
        sources = list(plant.suppliers)
        for backups in plant.backup_suppliers.values():
            sources.extend(s for s in backups if s not in sources)
        links.extend((plant, s) for s in sources)
    pairs = [(asset_id[id(p)], asset_id[id(s)]) for p, s in links]
    closed = closures(pairs, events, params.rail_flood_protection, params.rail_closure_days)
    if cyclone_entries:
        for pair, intervals in cyclone_closures(pairs, cyclone_entries, params.rail_cyclone_closure_days).items():
            closed[pair] = sorted(closed.get(pair, []) + intervals)
    for (plant, supplier), pair in zip(links, pairs):
        plant.rail_closures = {}
    for (plant, supplier), pair in zip(links, pairs):
        if pair in closed:
            plant.rail_closures[supplier] = closed[pair]


def simulate(params: Parameters, assets, asset_objects, firm_objects) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate hazards and supply-chain dynamics; return asset and firm results."""
    import geopandas as gpd

    from prisk.kernel import Kernel
    from prisk.tropical_cyclone import TropicalCycloneSim
    from prisk.tropical_cyclone.tc import knutson_rate_multipliers
    from prisk.utils import return_period_bin_rates

    np.random.seed(params.seed)
    kernel = Kernel(assets=asset_objects, insurers=[])
    assets_gpd = gpd.GeoDataFrame(assets, geometry=gpd.points_from_xy(assets.longitude, assets.latitude),
                                  crs="EPSG:4326")
    cyclones = TropicalCycloneSim(
        assets=assets_gpd, asset_objects=asset_objects, random_seed=params.seed,
        rate_multipliers=knutson_rate_multipliers(params.climate_scenario, params.tc_target_year,
                                                  params.tc_percentile))
    model = flood_model(params.tc_coupling)
    if params.hazards:
        cyclones.simulate(time_horizon=params.time_horizon * 365, kernel=kernel)
        entries = model.cyclone_entries(cyclones.event_times, cyclones.event_tracks)
        floods = [model.events(rate, params.time_horizon, entries, rp)
                  for rp, rate in return_period_bin_rates(RETURN_PERIODS).items()]
        events = pd.concat(floods).reset_index(drop=True) if floods else pd.DataFrame()
    else:
        cyclones.event_times, cyclones.event_tracks, cyclones.event_categories = [], [], []
        events = pd.DataFrame(columns=["basin", "return_period", "day"])
    send_flood_events(kernel, assets, asset_objects, events)
    if params.coastal_floods and params.hazards:
        send_coastal_events(kernel, assets, asset_objects, params)
    if params.rail_network and params.supply_chain_links:
        strong = None
        if params.rail_cyclone_closures:
            keep = [k for k, c in enumerate(cyclones.event_categories) if c >= params.rail_cyclone_category]
            strong = model.cyclone_entries([cyclones.event_times[k] for k in keep],
                                           [cyclones.event_tracks[k] for k in keep])
        set_rail_closures(assets, asset_objects, events, params, strong)
    kernel.run(time_horizon=int(params.time_horizon * 365), seed=params.seed)

    asset_results = pd.DataFrame([
        {
            "simulation": params.iteration, "asset": a.name,
            "impact": max(a.npv / a.base_value, 0) - 1, "set-up": "Basin-level dependence",
            "product": a.product, "exposure": a.base_value,
            "replacement_costs": a.total_replacement_costs,
            "business_disruption": a.total_business_disruption,
            "upstream_shocks": a.total_upstream_shocks,
            "downstream_shocks": a.total_downstream_shocks,
            "direct_disruptions": a.total_direct_disruptions,
            "upstream_impact": a.total_upstream_shocks / a.base_value,
            "downstream_impact": a.total_downstream_shocks / a.base_value,
        }
        for a in asset_objects
    ])
    firm_results = pd.DataFrame([
        {
            "simulation": params.iteration, "firm": f.name,
            "impact": max(f.npv / f.base_value, 0) - 1, "set-up": "Basin-level dependence",
            "exposure": f.base_value,
            "direct_damages": f.total_replacement_costs,
            "business_disruption": f.total_business_disruption,
            "upstream_shocks": f.upstream_shocks,
            "downstream_shocks": f.downstream_shocks,
            "direct_disruptions": f.direct_disruptions,
        }
        for f in firm_objects if f.base_value > 0
    ])
    return asset_results, firm_results


def run(params: Parameters) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One complete Monte Carlo run: network, hazards, dynamics, results."""
    assets, asset_objects, firm_objects = build_network(params)
    return simulate(params, assets, asset_objects, firm_objects)
