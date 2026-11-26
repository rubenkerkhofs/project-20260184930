"""Rail routes of the coal supply links (REVISION_NOTES.md section 13).

Builds the Indian railway graph from OpenStreetMap (Geofabrik extract, ways with
railway=rail, including sidings), connects every mine, terminal and power plant
to its nearest rail node, and finds the shortest rail route of

  * every supply-chain link (supplier -> plant), and
  * every candidate backup pair: plant and unlinked mine/terminal within
    ``--max-km`` (the backup suppliers of prisk.experiment.assign_backups).

For each route it records the rail distance, the river basins (HydroBASINS
level 6, the basins of the flood model) it crosses and points every
``--step-km`` along it (for cyclone winds). Links that are short or far from
the rail network are classified as local (merry-go-round rail, conveyor or road
from a pithead mine), which the hazards do not close.

Outputs (data/processed/rail/):
  routes.parquet   one row per (client, supplier) pair
  manifest.json    source extract, checksums and parameters

Usage::

    python scripts/build_rail_network.py            # downloads the extract if missing (1.7 GB)
"""

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prisk import paths  # noqa: E402

URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf"
OSM_DIR = paths.EXTERNAL / "osm"
PBF = OSM_DIR / "india-latest.osm.pbf"
RAIL_GPKG = OSM_DIR / "india-rail.gpkg"
OUT = paths.PROCESSED / "rail"
EARTH_KM = 6371.0


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> str:
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    expected = urllib.request.urlopen(URL + ".md5").read().decode().split()[0]
    if not PBF.exists() or md5(PBF) != expected:
        print(f"Downloading {URL} (1.7 GB)")
        urllib.request.urlretrieve(URL, PBF)
    if md5(PBF) != expected:
        raise RuntimeError("checksum of the OSM extract does not match")
    return expected


def extract_rail() -> None:
    """Ways with railway=rail (main lines, branches, sidings and yards) to a GeoPackage."""
    if RAIL_GPKG.exists() and RAIL_GPKG.stat().st_mtime > PBF.stat().st_mtime:
        return
    ogr2ogr = Path(sys.executable).parent / "ogr2ogr"
    subprocess.run([str(ogr2ogr), "-overwrite", "-f", "GPKG", str(RAIL_GPKG), str(PBF), "lines",
                    "-where", "railway = 'rail'", "-nln", "rail", "-select", "osm_id,name,railway,other_tags"],
                   check=True)


def to_xyz(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)] * EARTH_KM


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def build_graph(lines):
    """Graph whose nodes are way ends and vertices shared by several ways (junctions),
    and whose edges are the way pieces between them, weighted by length in km (the
    shortest of parallel pieces). Returns (csr matrix, node lon, node lat)."""
    from scipy.sparse import csr_matrix

    coords = [np.asarray(g.coords)[:, :2] for g in lines.geometry if g is not None and len(g.coords) > 1]
    allpts = np.round(np.concatenate(coords), 7)
    keys, inverse, counts = np.unique(allpts, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    is_node = counts > 1
    ends = np.cumsum([len(c) for c in coords])
    is_node[inverse[ends - 1]] = True
    is_node[inverse[np.r_[0, ends[:-1]]]] = True
    node_id = -np.ones(len(keys), dtype=np.int64)
    node_id[is_node] = np.arange(is_node.sum())
    rows, cols, weights = [], [], []
    start = 0
    for c in coords:
        idx = inverse[start:start + len(c)]
        start += len(c)
        seg = haversine(c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1])
        acc, last = 0.0, node_id[idx[0]]
        for k in range(1, len(c)):
            acc += seg[k - 1]
            nid = node_id[idx[k]]
            if nid >= 0:
                if nid != last:
                    rows.append(last)
                    cols.append(nid)
                    weights.append(acc)
                acc, last = 0.0, nid
    edges = pd.DataFrame({"a": rows + cols, "b": cols + rows, "w": weights + weights})
    edges = edges.groupby(["a", "b"], as_index=False).w.min()
    n = int(is_node.sum())
    graph = csr_matrix((edges.w.to_numpy(), (edges.a.to_numpy(), edges.b.to_numpy())), shape=(n, n))
    nodes = keys[is_node]
    return graph, nodes[:, 0], nodes[:, 1]


def join_fragments(graph, lon, lat, max_gap_km: float):
    """Joins every fragment of the graph to the main network at its closest node if
    the gap is at most ``max_gap_km`` (OSM lines that meet without sharing a node, at
    stations and sidings). Returns the graph and a mask of the main-network nodes."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    _, label = connected_components(graph, directed=False)
    main = np.bincount(label).argmax()
    xyz = to_xyz(lon, lat)
    main_nodes = np.flatnonzero(label == main)
    tree = cKDTree(xyz[main_nodes])
    dist, nearest = tree.query(xyz[label != main])
    others = np.flatnonzero(label != main)
    frame = pd.DataFrame({"node": others, "component": label[others], "km": dist, "to": main_nodes[nearest]})
    best = frame.loc[frame.groupby("component").km.idxmin()]
    best = best[best.km <= max_gap_km]
    extra = csr_matrix((np.r_[best.km, best.km], (np.r_[best.node, best.to], np.r_[best.to, best.node])),
                       shape=graph.shape)
    graph = (graph + extra).tocsr()
    _, label = connected_components(graph, directed=False)
    return graph, label == np.bincount(label).argmax(), len(best)


def path_nodes(predecessors: np.ndarray, target: int) -> list:
    out = []
    while target >= 0:
        out.append(target)
        target = predecessors[target]
    return out[::-1]


def sample_path(lon: np.ndarray, lat: np.ndarray, step_km: float) -> np.ndarray:
    """Points every ``step_km`` along a polyline (lon, lat), including both ends."""
    if len(lon) == 1:
        return np.c_[lon, lat]
    seg = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    dist = np.r_[0, np.cumsum(seg)]
    at = np.r_[np.arange(0, dist[-1], step_km), dist[-1]]
    return np.c_[np.interp(at, dist, lon), np.interp(at, dist, lat)]


def asset_table() -> tuple:
    book = pd.read_excel(paths.SUPPLY_CHAIN_WORKBOOK, sheet_name=None)
    assets = book["assets"].drop_duplicates("asset_id").copy()
    assets["kind"] = np.select([assets["product"].str.contains("power"), assets["product"].str.contains("terminal coal")],
                               ["power", "terminal"], "mine")
    return assets, book["supply chain"].drop_duplicates(["client", "supplier"])


def pairs(assets: pd.DataFrame, links: pd.DataFrame, max_km: float) -> pd.DataFrame:
    """Supply links plus every plant x mine/terminal pair within ``max_km`` (backup candidates)."""
    plants = assets[assets.kind == "power"]
    suppliers = assets[assets.kind != "power"]
    d = haversine(plants.longitude.to_numpy()[:, None], plants.latitude.to_numpy()[:, None],
                  suppliers.longitude.to_numpy()[None], suppliers.latitude.to_numpy()[None])
    i, j = np.nonzero(d <= max_km)
    out = pd.DataFrame({"client": plants.asset_id.to_numpy()[i], "supplier": suppliers.asset_id.to_numpy()[j]})
    linked = links[["client", "supplier"]].assign(linked=True)
    out = pd.concat([out, links[["client", "supplier"]]]).drop_duplicates()
    out = out.merge(linked, how="left", on=["client", "supplier"])
    out["linked"] = out["linked"].astype("boolean").fillna(False).astype(bool)
    return out


def main() -> None:
    import geopandas as gpd
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-km", type=float, default=1000.0, help="maximum distance of backup pairs")
    parser.add_argument("--local-km", type=float, default=25.0,
                        help="links shorter than this (straight line) are local, not mainline rail")
    parser.add_argument("--access-km", type=float, default=25.0,
                        help="assets farther than this from a rail node are served by road (local)")
    parser.add_argument("--step-km", type=float, default=5.0, help="spacing of the route points")
    parser.add_argument("--gap-km", type=float, default=1.0,
                        help="fragments within this distance of the main network are joined to it")
    args = parser.parse_args()

    checksum = download()
    extract_rail()
    lines = gpd.read_file(RAIL_GPKG, layer="rail")
    graph, node_lon, node_lat = build_graph(lines)
    graph, on_main, n_joined = join_fragments(graph, node_lon, node_lat, args.gap_km)
    main_km = float(graph[on_main][:, on_main].sum() / 2)
    print(f"Rail graph: {len(lines):,} ways, {graph.shape[0]:,} nodes, {graph.nnz // 2:,} edges, "
          f"{graph.sum() / 2:,.0f} km; {n_joined} fragments joined, main network {main_km:,.0f} km")

    # assets connect to the nearest node of the main network
    assets, links = asset_table()
    main_nodes = np.flatnonzero(on_main)
    tree = cKDTree(to_xyz(node_lon[main_nodes], node_lat[main_nodes]))
    access_km, nearest = tree.query(to_xyz(assets.longitude.to_numpy(), assets.latitude.to_numpy()))
    assets = assets.assign(rail_node=main_nodes[nearest], access_km=access_km).set_index("asset_id")

    table = pairs(assets.reset_index(), links, args.max_km)
    plants = table.client.unique()
    sources = assets.loc[plants, "rail_node"].to_numpy()
    dist, pred = dijkstra(graph, directed=False, indices=sources, return_predecessors=True)
    row_of = {p: k for k, p in enumerate(plants)}

    from prisk.experiment import _basins

    basins = _basins()  # the basins of the flood model (HydroBASINS level 6, India)
    records = []
    for client, supplier, linked in table[["client", "supplier", "linked"]].itertuples(index=False):
        c, s = assets.loc[client], assets.loc[supplier]
        k = row_of[client]
        rail_km = dist[k, s.rail_node]
        straight = float(haversine(c.longitude, c.latitude, s.longitude, s.latitude))
        local = straight < args.local_km or max(c.access_km, s.access_km) > args.access_km or not np.isfinite(rail_km)
        if local:
            nodes = []
            pts = np.array([[s.longitude, s.latitude], [c.longitude, c.latitude]])
        else:
            nodes = path_nodes(pred[k], s.rail_node)
            pts = sample_path(node_lon[nodes], node_lat[nodes], args.step_km)
        records.append({"client": client, "supplier": supplier, "linked": linked, "mode": "local" if local else "rail",
                        "straight_km": straight, "rail_km": float(rail_km) if not local else np.nan,
                        "access_client_km": float(c.access_km), "access_supplier_km": float(s.access_km),
                        "lon": pts[:, 0].tolist(), "lat": pts[:, 1].tolist()})
    routes = pd.DataFrame(records)

    # basins crossed by each rail route (points every step_km; local links: none)
    rail = routes[routes["mode"] == "rail"]
    pts = pd.DataFrame({"route": np.repeat(rail.index.to_numpy(), rail.lon.str.len()),
                        "lon": np.concatenate(rail.lon.to_numpy()), "lat": np.concatenate(rail.lat.to_numpy())})
    gpts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs="EPSG:4326")
    joined = gpts.sjoin(basins.to_crs("EPSG:4326"), how="left", predicate="within")
    crossed = (joined.dropna(subset=["HYBAS_ID"]).assign(HYBAS_ID=lambda x: x.HYBAS_ID.astype("int64").astype(str))
               .groupby("route").HYBAS_ID.agg(lambda x: sorted(set(x))))
    routes["basins"] = [crossed.get(i, []) for i in routes.index]

    OUT.mkdir(parents=True, exist_ok=True)
    routes.to_parquet(OUT / "routes.parquet", index=False)
    manifest = {"source": URL, "md5": checksum, "pbf_size": PBF.stat().st_size,
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "parameters": vars(args),
                "graph": {"nodes": int(graph.shape[0]), "edges": int(graph.nnz // 2), "km": float(graph.sum() / 2),
                          "fragments_joined": int(n_joined), "main_network_km": main_km},
                "pairs": int(len(routes)), "linked": int(routes.linked.sum()),
                "rail_links": int(((routes["mode"] == "rail") & routes.linked).sum())}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    linked_routes = routes[routes.linked]
    print(f"{len(routes):,} pairs ({len(linked_routes)} supply links: "
          f"{(linked_routes['mode'] == 'rail').sum()} by mainline rail, {(linked_routes['mode'] == 'local').sum()} local); "
          f"median rail/straight distance {np.nanmedian(linked_routes.rail_km / linked_routes.straight_km):.2f}")


if __name__ == "__main__":
    main()
