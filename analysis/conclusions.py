"""Robustness of the key conclusions (REVISION_NOTES.md section 26).

The robustness checks test the paper's conclusions, not the size of the losses. Every robustness
variant (tables.BEHAVIOUR) is run with twins (config ``conclusion_checks``: high protection with its
counterfactual, degree- and exposure-based protection of 100 assets, twice the observed coal stocks) on the same
seeds, so every comparison is paired run by run. Each conclusion has one statistic and a 90% paired
bootstrap interval; it **holds** if the interval lies on the conclusion's side of the threshold,
**fails** if it lies on the other side, and is **inconclusive** otherwise.

C1  Supply chains are a material part of the loss: share of the loss = mean(linked - isolated) /
    mean(linked) >= MATERIAL.
C2  Supply chains weigh more in the tail: share in the worst TAIL of runs minus the share over all
    runs > 0.
C3  Supply-chain losses persist under better protection: share at 100-year protection minus the
    share at 5-year protection > 0 (the share rises as direct damage is protected away).
C4  Protection targeted by asset-level risk beats protection by number of links in the tail: worst-1% loss
    with 100 assets protected by network degree minus by the own-loss ranking > 0 (redefined 2026-12-01; before:
    network-informed beats exposure-based protection, which the revised paper no longer claims).
C5  Coal stocks are no substitute for targeted protection: worst-1% loss with twice the coal stocks minus
    with 100 assets protected by degree > 0.
C6  Protecting the assets with the highest expected own loss beats exposure-based protection in the tail:
    worst-1% loss with 100 assets protected by exposure minus by the own-loss ranking > 0 (section 41).
C7  Accounting for spillovers improves the choice of assets: worst-1% loss with 100 assets protected by the
    own-loss ranking minus by the systemic ranking (loss avoided, spillovers included) > 0 (section 41).
    Holds = spillovers change which assets to protect; fails or inconclusive = they do not.

Losses (mean, worst 1%) are reported alongside, as context.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from analysis import data
from analysis.tables import BEHAVIOUR, adaptation_name, esc, main_name
from prisk.provenance import TWIN_SEPARATOR

MATERIAL = 0.10  # C1: a supply-chain share of at least 10% of the loss
TAIL = 0.05      # C2: worst 5% of runs
ES_LEVEL = 0.01  # C4-C7: worst 1% of runs
N_BOOT = 500
LEVEL = 0.90

PAPER_CONCLUSIONS = ["C1", "C2", "C3", "C4", "C5"]  # the paper and SI report these (authors); C6, C7 slides only
CONCLUSIONS = {
    "C1": "Supply chains are a material part of the loss",
    "C2": "Their share is larger in the tail",
    "C3": "Their share rises with protection",
    "C4": "Asset-level risk beats number of links as a protection ranking (worst 1%)",
    "C5": "Coal stocks are no substitute for targeted protection (worst 1%)",
    "C6": "Ranking by expected own loss beats exposure-based protection (worst 1%)",
    "C7": "Spillovers improve the choice of assets to protect (worst 1%)",
}
CELL = {  # what the number in a cell of the conclusions matrix is
    "C1": "supply-chain share of the loss",
    "C2": "share in the worst 5% minus share over all runs",
    "C3": "share at 100-year minus at 5-year protection",
    "C4": "worst-1% loss, degree minus own-loss ranking (100 assets)",
    "C5": "worst-1% loss, twice the stocks minus degree (100 assets)",
    "C6": "worst-1% loss, exposure minus own-loss ranking (100 assets)",
    "C7": "worst-1% loss, own-loss minus systemic ranking (100 assets)",
}
SHORT = {"C1": "Material", "C2": "Tail", "C3": "Protection", "C4": "Adaptation", "C5": "Stocks", "C6": "Ranking",
         "C7": "Spillover"}
TWINS = ("high", "high_isolated", "degree_100", "exposure_100", "stock_50", "own_loss_100", "systemic_loss_100")


def twins(name: str, isolated: str) -> dict:
    """Experiments of one variant: linked, isolated and the twins (None if not run)."""
    if name == main_name("ssp585", 5):
        return {"linked": name, "isolated": isolated, "high": main_name("ssp585", 100),
                "high_isolated": "ssp585_high_protection_isolated",
                "degree_100": adaptation_name("highest_degree", 100),
                "exposure_100": adaptation_name("highest_exposure", 100),
                "stock_50": main_name("ssp585", 5, 50),
                "own_loss_100": adaptation_name("own_loss", 100),
                "systemic_loss_100": adaptation_name("systemic_loss", 100)}
    out = {"linked": name, "isolated": isolated}
    experiments = data.config()["experiments"]
    for twin in TWINS:
        candidate = f"{name}{TWIN_SEPARATOR}{twin}"
        out[twin] = candidate if candidate in experiments else None
    if name == main_name("present", 5):
        out["high"], out["high_isolated"] = main_name("present", 100), "present_high_protection_isolated"
    if name.startswith("ssp585_low_protection_network_"):
        out["degree_100"], out["exposure_100"] = f"{name}_highest_degree_100", f"{name}_highest_exposure_100"
        out["own_loss_100"], out["systemic_loss_100"] = f"{name}_own_loss_100", f"{name}_systemic_loss_100"
    return out


def _es(x: np.ndarray, q: float) -> float:
    k = max(1, int(np.ceil(q * len(x))))
    return float(np.partition(x, k - 1)[:k].mean())  # losses are negative: the k smallest values


def _statistics(runs: dict) -> dict:
    """The statistics from aligned arrays of portfolio losses (negative = loss)."""
    out = {}
    linked, iso = runs["linked"], runs["isolated"]
    effect = linked - iso
    out["C1"] = effect.mean() / linked.mean()
    worst = linked <= np.quantile(linked, TAIL)
    out["C2"] = effect[worst].mean() / linked[worst].mean() - out["C1"]
    if "high" in runs and "high_isolated" in runs:
        h = runs["high"]
        out["C3"] = (h - runs["high_isolated"]).mean() / h.mean() - out["C1"]
    if "degree_100" in runs and "own_loss_100" in runs:
        out["C4"] = _es(runs["own_loss_100"], ES_LEVEL) - _es(runs["degree_100"], ES_LEVEL)
    if "degree_100" in runs and "stock_50" in runs:
        out["C5"] = _es(runs["degree_100"], ES_LEVEL) - _es(runs["stock_50"], ES_LEVEL)
    if "own_loss_100" in runs and "exposure_100" in runs:
        out["C6"] = _es(runs["own_loss_100"], ES_LEVEL) - _es(runs["exposure_100"], ES_LEVEL)
    if "systemic_loss_100" in runs and "own_loss_100" in runs:
        out["C7"] = _es(runs["systemic_loss_100"], ES_LEVEL) - _es(runs["own_loss_100"], ES_LEVEL)
    return out


THRESHOLD = {"C1": MATERIAL, "C2": 0.0, "C3": 0.0, "C4": 0.0, "C5": 0.0, "C6": 0.0, "C7": 0.0}


def verdict(lo: float, hi: float, threshold: float) -> str:
    if np.isnan(lo):
        return "n/a"
    if lo > threshold:
        return "holds"
    if hi < threshold:
        return "fails"
    return "inconclusive"


def evaluate(name: str, isolated: str, seed: int = 1) -> dict:
    """Statistics, intervals and verdicts of the conclusions under one variant."""
    exps = {k: v for k, v in twins(name, isolated).items() if v and data.available(v)}
    frames = {k: data.portfolio(v).loss for k, v in exps.items()}
    seeds = None
    for f in frames.values():
        seeds = f.index if seeds is None else seeds.intersection(f.index)
    runs = {k: f.loc[seeds].to_numpy() for k, f in frames.items()}
    point = _statistics(runs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(seeds), len(seeds))
        draws.append(_statistics({k: v[idx] for k, v in runs.items()}))
    draws = pd.DataFrame(draws)
    out = {"experiment": name, "n_seeds": len(seeds),
           "mean": float(runs["linked"].mean()), "es1": _es(runs["linked"], ES_LEVEL)}
    for c in CONCLUSIONS:
        if c in point:
            lo, hi = np.quantile(draws[c], [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
            out.update({c: point[c], f"{c}_lo": lo, f"{c}_hi": hi, f"{c}_verdict": verdict(lo, hi, THRESHOLD[c])})
        else:
            out.update({c: np.nan, f"{c}_lo": np.nan, f"{c}_hi": np.nan, f"{c}_verdict": "n/a"})
    return out


@lru_cache(maxsize=None)
def table_conclusions() -> tuple:
    """Verdicts of every variant (cached: used by the table and several figures; do not modify)."""
    out, missing = [], []
    for group, label, name, iso, macro in BEHAVIOUR:
        if name == main_name("ssp585", 100):
            continue  # high protection is itself the twin of C3
        if not (data.available(name) and data.available(iso)):
            missing.append(name)
            continue
        out.append({"group": group, "variant": label, "macro": macro, **evaluate(name, iso)})
    return pd.DataFrame(out), missing


def _cell(r, c) -> str:
    v = r[f"{c}_verdict"]
    if v == "n/a":
        return "--"
    value = f"{100 * r[c]:.0f}" if c in ("C1", "C2", "C3") else f"{r[c]:.2f}"
    mark = {"holds": r"\checkmark", "fails": r"$\times$", "inconclusive": "?"}[v]
    return f"{mark} {value}"


def tex_conclusions(t: pd.DataFrame) -> str:
    lines, group = [], None
    for _, r in t.iterrows():
        first = r.group != group
        if first and group is not None:
            lines.append(r"\midrule")
        group = r.group
        cells = " & ".join(_cell(r, c) for c in PAPER_CONCLUSIONS)
        lines.append(f"{esc(r.group) if first else ''} & {esc(r.variant)} & {cells} & {-r['mean']:.2f} & {-r.es1:.2f} \\\\")
    return "\n".join(lines) + "\n"


def numbers(t: pd.DataFrame) -> list:
    """LaTeX macros: verdict counts per conclusion and per variant."""
    lines = []
    for c in CONCLUSIONS:
        v = t[f"{c}_verdict"]
        tested = (v != "n/a").sum()
        lines.append(f"\\newcommand{{\\conc{SHORT[c]}Holds}}{{{int((v == 'holds').sum())}}}")
        lines.append(f"\\newcommand{{\\conc{SHORT[c]}Tested}}{{{int(tested)}}}")
    for _, r in t.iterrows():
        verdicts = [r[f"{c}_verdict"] for c in CONCLUSIONS if r[f"{c}_verdict"] != "n/a"]
        holds = sum(v == "holds" for v in verdicts)
        lines.append(f"\\newcommand{{\\concHolds{r.macro}}}{{{holds}/{len(verdicts)}}}")
    lines.append(f"\\newcommand{{\\concVariants}}{{{len(t)}}}")
    return lines
