"""Alternative supply-chain networks (referee 2, point 1; REVISION_NOTES.md section 24).

The supplier-client links are reconstructed, so the robustness of the results to the
network is tested on ensembles of alternative networks. The assets do not change: every
mine, terminal and plant keeps its location, capacity, hazard exposure and value, and the
portfolio is the same 445 assets. Only who supplies whom changes.

Variants (``Parameters.network_variant``):

* ``rewired``: degree-preserving rewiring with geographic constraints. Double-edge swaps
  (s1 -> c1, s2 -> c2) => (s1 -> c2, s2 -> c1) between links of the same coal grade,
  accepted only if both new links fall in the same distance band as the links they replace
  and have a route in the rail table (scripts/build_rail_network.py). Every supplier keeps
  its out-degree, every plant its in-degree and grade mix, and the distribution of link
  distances (pithead links stay pithead links) is kept band by band. The reconstructed
  network is made of blocks (plants linked to the mines of one Coal India subsidiary), so
  with the fine bands only about a quarter of the links change.
* ``rewired_coarse``: the same with three bands (local < 25 km, regional < 400 km, long
  distance): about 58% of the links change, and the median link distance doubles. Together
  the two bracket the trade-off between geographic realism and strength of the rewiring.
* ``drop``: a share ``network_fraction`` of the links is removed at random (spurious links
  in the reconstruction); no asset loses its last link, so the portfolio is unchanged.
* ``add``: ``network_fraction`` x the number of links is added (links missing from the
  reconstruction): a plant gets a new supplier of a grade it already buys, drawn so that the
  new links follow the observed distribution of link distances.

* ``hub`` (hypothetical, section 43; not a reconstruction): supply concentrated in hubs. Per coal grade,
  ``HUB_SHARE`` of the suppliers, drawn at random regardless of size, become hubs; every other supplier keeps
  only its observed link to its largest client, and every plant gets, for each grade it buys, a link to the
  nearest hub of that grade with a rail route. Most plants then get most of their coal from one hub.

Each run draws one network of the ensemble: draw ``seed % network_draws``. Experiments with
the same seeds (e.g. the adaptation strategies) therefore run on the same networks and the
same hazard events, and per-network results are the runs with the same draw.
"""

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from prisk import paths

VARIANTS = ("observed", "rewired", "rewired_coarse", "drop", "add", "hub")
# distance bands (km) of the rewiring and of the distance profile of added links
DISTANCE_BANDS = np.array([0, 25, 50, 100, 200, 400, 700, 1000, np.inf])
COARSE_BANDS = np.array([0, 25, 400, np.inf])
SWAPS_PER_LINK = 50  # swap attempts per link
_VARIANT_CODE = {"rewired": 1, "drop": 2, "add": 3, "rewired_coarse": 4, "hub": 5}
HUB_SHARE = 0.05  # share of the suppliers of each grade that become hubs (variant hub)


@lru_cache(maxsize=None)
def known_pairs() -> frozenset:
    """(client, supplier) pairs with a route (rail or local): every supply link and every
    plant x mine/terminal pair within the backup radius (scripts/build_rail_network.py)."""
    table = pd.read_parquet(paths.require(paths.RAIL_ROUTES), columns=["client", "supplier"])
    return frozenset(zip(table["client"], table["supplier"]))


def _distances(assets: pd.DataFrame) -> Tuple[Dict[str, int], np.ndarray]:
    from prisk.experiment import distances_km

    index = {a: i for i, a in enumerate(assets["asset_id"])}
    lat, lon = assets["latitude"].to_numpy(), assets["longitude"].to_numpy()
    return index, distances_km(lat, lon, lat, lon)


def band(km, bands: np.ndarray = DISTANCE_BANDS) -> np.ndarray:
    return np.searchsorted(bands, km, side="right") - 1


def rewire(links: pd.DataFrame, assets: pd.DataFrame, rng: np.random.Generator,
           swaps_per_link: int = SWAPS_PER_LINK, pairs: frozenset = None,
           bands: np.ndarray = DISTANCE_BANDS) -> pd.DataFrame:
    """Degree-, grade- and distance-band-preserving double-edge swaps (see the module docstring)."""
    pairs = known_pairs() if pairs is None else pairs
    index, d = _distances(assets)
    client = links["client"].tolist()
    supplier = links["supplier"].tolist()
    product = links["product"].to_numpy()
    existing = set(zip(client, supplier))

    def km(c, s):
        return d[index[c], index[s]]

    groups = [np.flatnonzero(product == p) for p in np.unique(product)]
    groups = [g for g in groups if len(g) > 1]
    sizes = np.array([len(g) for g in groups], dtype=float)
    for _ in range(swaps_per_link * len(links)):
        g = groups[rng.choice(len(groups), p=sizes / sizes.sum())]
        i, j = rng.choice(g, size=2, replace=False)
        c1, s1, c2, s2 = client[i], supplier[i], client[j], supplier[j]
        if c1 == c2 or s1 == s2:
            continue
        new_i, new_j = (c2, s1), (c1, s2)  # supplier s1 now serves c2, s2 serves c1
        if new_i in existing or new_j in existing or new_i not in pairs or new_j not in pairs:
            continue
        if band(km(c2, s1), bands) != band(km(c1, s1), bands) or band(km(c1, s2), bands) != band(km(c2, s2), bands):
            continue
        existing -= {(c1, s1), (c2, s2)}
        existing |= {new_i, new_j}
        client[i], client[j] = c2, c1
    out = links.copy()
    out["client"] = client
    return out.reset_index(drop=True)


def drop(links: pd.DataFrame, fraction: float, rng: np.random.Generator) -> pd.DataFrame:
    """Remove ``fraction`` of the links at random, never the last link of an asset."""
    target = int(round(fraction * len(links)))
    out_degree = links["supplier"].value_counts().to_dict()
    in_degree = links["client"].value_counts().to_dict()
    keep = np.ones(len(links), dtype=bool)
    removed = 0
    for k in rng.permutation(len(links)):
        if removed >= target:
            break
        c, s = links.at[k, "client"], links.at[k, "supplier"]
        if out_degree[s] > 1 and in_degree[c] > 1:
            keep[k] = False
            out_degree[s] -= 1
            in_degree[c] -= 1
            removed += 1
    return links[keep].reset_index(drop=True)


def add(links: pd.DataFrame, assets: pd.DataFrame, fraction: float, rng: np.random.Generator,
        pairs: frozenset = None) -> pd.DataFrame:
    """Add ``fraction`` x len(links) links: plant -> supplier of a grade the plant already buys,
    with a route, weighted so that the new links follow the observed distance-band shares."""
    pairs = known_pairs() if pairs is None else pairs
    index, d = _distances(assets)
    existing = set(zip(links["client"], links["supplier"]))
    grade = links.drop_duplicates("supplier").set_index("supplier")["product"]
    by_grade = {p: list(g.index) for p, g in grade.groupby(grade)}
    candidates = [(c, s, p) for c, ps in links.groupby("client")["product"].unique().items()
                  for p in ps for s in by_grade[p] if (c, s) not in existing and (c, s) in pairs]
    if not candidates:
        return links.copy()
    observed_band = band(np.array([d[index[c], index[s]] for c, s in existing]))
    candidate_band = band(np.array([d[index[c], index[s]] for c, s, _ in candidates]))
    n_bands = len(DISTANCE_BANDS) - 1
    p_obs = np.bincount(observed_band, minlength=n_bands) / len(observed_band)
    n_cand = np.bincount(candidate_band, minlength=n_bands)
    weight = p_obs[candidate_band] / np.maximum(n_cand[candidate_band], 1)
    target = min(int(round(fraction * len(links))), int((weight > 0).sum()))
    chosen = rng.choice(len(candidates), size=target, replace=False, p=weight / weight.sum())
    recipe = links["recipe"].iloc[0] if "recipe" in links else np.nan
    new = pd.DataFrame([{"client": candidates[k][0], "supplier": candidates[k][1], "recipe": recipe,
                         "product": candidates[k][2]} for k in chosen])
    return pd.concat([links, new[links.columns]], ignore_index=True)


def hub(links: pd.DataFrame, assets: pd.DataFrame, rng: np.random.Generator, share: float = HUB_SHARE,
        pairs: frozenset = None) -> pd.DataFrame:
    """Hypothetical hub-and-spoke network (see the module docstring)."""
    from prisk.experiment import Parameters, physical_output

    pairs = known_pairs() if pairs is None else pairs
    index, d = _distances(assets)
    portfolio = assets.drop_duplicates("asset_id").reset_index(drop=True)
    flow = pd.Series(physical_output(portfolio, Parameters()).to_numpy(), index=portfolio["asset_id"].to_numpy())
    grade = links.drop_duplicates("supplier").set_index("supplier")["product"]
    hubs = {}
    for g, suppliers in grade.groupby(grade):
        k = max(1, int(round(share * len(suppliers))))
        hubs[g] = list(rng.permutation(sorted(suppliers.index))[:k])
    is_hub = {s for h in hubs.values() for s in h}
    keep = links[~links["supplier"].isin(is_hub)].copy()
    keep["_need"] = keep["client"].map(flow)
    keep = keep.sort_values("_need", ascending=False, kind="stable").drop_duplicates("supplier").drop(columns="_need")
    recipe = links["recipe"].iloc[0] if "recipe" in links else np.nan
    new = []
    for c, grades in links.groupby("client")["product"].unique().items():
        for g in grades:
            options = sorted(hubs[g], key=lambda s: d[index[c], index[s]])
            options = [s for s in options if (c, s) in pairs] or options
            new.append({"client": c, "supplier": options[0], "recipe": recipe, "product": g})
    out = pd.concat([keep[links.columns], pd.DataFrame(new)[links.columns]], ignore_index=True)
    return out.drop_duplicates(["client", "supplier"]).reset_index(drop=True)


def perturb(links: pd.DataFrame, assets: pd.DataFrame, variant: str, fraction: float, draw: int) -> pd.DataFrame:
    """Draw ``draw`` of the ensemble of ``variant`` (links: client, supplier, recipe, product;
    assets: the portfolio, with asset_id, latitude and longitude)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown network_variant {variant!r}; use one of {VARIANTS}")
    if variant == "observed":
        return links
    rng = np.random.default_rng([_VARIANT_CODE[variant], int(round(1000 * fraction)), int(draw)])
    links = links.reset_index(drop=True)
    if variant == "rewired":
        return rewire(links, assets, rng)
    if variant == "rewired_coarse":
        return rewire(links, assets, rng, bands=COARSE_BANDS)
    if variant == "drop":
        return drop(links, fraction, rng)
    if variant == "hub":
        return hub(links, assets, rng)
    return add(links, assets, fraction, rng)


def summary(links: pd.DataFrame, observed: pd.DataFrame, assets: pd.DataFrame) -> dict:
    """Key statistics of a network, compared with the observed one."""
    index, d = _distances(assets)
    km = np.array([d[index[c], index[s]] for c, s in zip(links["client"], links["supplier"])])
    same = set(zip(links["client"], links["supplier"])) & set(zip(observed["client"], observed["supplier"]))
    out_deg, in_deg = links["supplier"].value_counts(), links["client"].value_counts()
    return {"links": len(links), "shared_with_observed": len(same) / len(observed),
            "max_out_degree": int(out_deg.max()), "mean_out_degree": out_deg.mean(),
            "max_in_degree": int(in_deg.max()), "mean_in_degree": in_deg.mean(),
            "median_km": float(np.median(km)), "share_below_25km": float((km < 25).mean()),
            "p90_km": float(np.quantile(km, 0.9))}
