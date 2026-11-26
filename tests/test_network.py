"""Alternative supply-chain networks (prisk.network): invariants of each ensemble."""

import numpy as np
import pandas as pd
import pytest

from prisk import network


def toy():
    """Two coal grades; plants and mines on a line (0.1 degree ~ 11 km apart)."""
    assets = pd.DataFrame({
        "asset_id": [f"P{i}" for i in range(6)] + [f"M{i}" for i in range(8)],
        "latitude": 20.0,
        "longitude": [80 + 0.5 * i for i in range(6)] + [80 + 0.4 * i for i in range(8)],
    })
    rows = [(f"P{c}", f"M{s}", "sub" if s < 6 else "lig") for c in range(6) for s in range(8)
            if abs(c - s) <= 1 or (s >= 6 and c >= 4)]
    links = pd.DataFrame(rows, columns=["client", "supplier", "product"]).assign(recipe=0.1)
    pairs = frozenset((c, s) for c in assets.asset_id[:6] for s in assets.asset_id[6:])
    return links[["client", "supplier", "recipe", "product"]], assets, pairs


def test_rewire_keeps_degrees_grades_and_bands():
    links, assets, pairs = toy()
    for bands in (network.DISTANCE_BANDS, network.COARSE_BANDS):
        out = network.rewire(links, assets, np.random.default_rng(1), pairs=pairs, bands=bands)
        assert out.supplier.value_counts().sort_index().equals(links.supplier.value_counts().sort_index())
        assert out.client.value_counts().sort_index().equals(links.client.value_counts().sort_index())
        mix = lambda x: x.groupby(["client", "product"]).size().sort_index()  # noqa: E731
        assert mix(out).equals(mix(links))
        assert not out.duplicated(["client", "supplier"]).any()
        index, d = network._distances(assets)
        km = lambda x: network.band(np.array([d[index[c], index[s]] for c, s in zip(x.client, x.supplier)]), bands)  # noqa: E731
        assert (np.bincount(km(out)) == np.bincount(km(links))).all()


def test_drop_keeps_every_asset():
    links, assets, _ = toy()
    out = network.drop(links, 0.25, np.random.default_rng(2))
    assert len(out) == len(links) - round(0.25 * len(links))
    assert set(out.client) | set(out.supplier) == set(links.client) | set(links.supplier)


def test_add_new_links_of_grades_the_plant_buys():
    links, assets, pairs = toy()
    out = network.add(links, assets, 0.25, np.random.default_rng(3), pairs=pairs)
    assert len(out) > len(links)
    assert not out.duplicated(["client", "supplier"]).any()
    grades = links.groupby("client")["product"].apply(set)
    new = out.iloc[len(links):]
    assert all(p in grades[c] for c, p in zip(new.client, new["product"]))
    assert set(new.supplier) <= set(links.supplier)


def test_draws_are_reproducible_and_differ():
    links, assets, pairs = toy()
    a = network.drop(links, 0.25, np.random.default_rng([2, 250, 0]))
    b = network.drop(links, 0.25, np.random.default_rng([2, 250, 0]))
    c = network.drop(links, 0.25, np.random.default_rng([2, 250, 1]))
    assert a.equals(b) and not a.equals(c)
    assert network.perturb(links, assets, "observed", 0.25, 0) is links
    with pytest.raises(ValueError):
        network.perturb(links, assets, "random", 0.25, 0)
