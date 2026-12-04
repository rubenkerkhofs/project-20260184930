"""Protection strategies at 25-year protection (main text, Fig. 2c; Supplementary Sections R5-R6).

Writes to results/tables/:
  adaptation_strategies.csv, adaptation_supply_chain_gain.csv   data of Fig. 2c
  tableR5_strategies.tex, tableR5_budget.tex, tableR6_hypothetical.tex   SI table rows
  adaptation_numbers.tex   \\pa... macros of the adaptation section

Losses are positive here (% of portfolio value). The gain from supply-chain information compares
exposure x (value + dependence) with exposure x value on the same seeds: change in the mean loss avoided
and in the mean of the worst 1% of runs. Network statistics are computed from the asset, hazard and
link data (observed network, and the 100 hub networks of the hub experiments).

Usage::

    python -m analysis.adaptation
"""
import contextlib
import io
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis import data
from prisk import experiment, paths

SCENARIOS = ["present", "ssp585"]
NUMBERS = [25, 50, 100]
BUDGETS = [5, 10, 20]
STRATEGIES = {  # experiment strategy: (key of Fig. 2c, label of Table R28)
    "random": ("random", "Random"),
    "highest_degree": ("degree", "Most links"),
    "expected_exposure": ("exposure", "Exposure"),
    "exposure_value": ("exposure_x_value", "Exposure $\\times$ value"),
    "exposure_value_dependence": ("exposure_x_value_dependence", "Exposure $\\times$ (value + dependence)"),
}
BUDGET_STRATEGIES = ["random", "exposure_value", "exposure_value_dependence"]
SETTINGS = {  # Table R32 / Fig. 2c: label, no-protection experiment, pattern of the protected experiments
    "observed": ("Observed", "ssp585_25_inventory_medium_protection", "ssp585_25_inventory_medium_protection_{}_{}"),
    "rigid": ("Rigid contracts", "ssp585_medium_protection_rigid", "ssp585_medium_protection_rigid_{}_{}"),
    "hubs": ("Hubs", "ssp585_medium_protection_hub", "ssp585_medium_protection_hub_{}_{}"),
    "hubs_rigid": ("Hubs and rigid contracts", "ssp585_medium_protection_hub_rigid",
                   "ssp585_medium_protection_hub_rigid_{}_{}"),
}
N_BOOT = 1000
COUNT_SEEDS = 200  # draws of random protection used to count the assets a budget buys


def base(scenario: str) -> str:
    return f"{scenario}_25_inventory_medium_protection"


def loss(name: str) -> pd.Series:
    return -data.portfolio(name).loss


def es1(values) -> float:
    v = np.sort(np.asarray(values))[::-1]
    return float(v[: max(1, int(len(v) * 0.01))].mean())


def mean_ci(values, rng) -> tuple:
    v = np.asarray(values)
    draws = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    return tuple(np.quantile(draws, [0.05, 0.95]))


def gain(none: pd.Series, ref: pd.Series, alt: pd.Series, rng) -> dict:
    """Change (%) from ref to alt in the mean loss avoided (with 90% paired bootstrap interval) and in the
    mean of the worst 1% of runs after protection."""
    b, r, s = (x.reindex(none.index).to_numpy() for x in (none, ref, alt))

    def change(i):
        return 100 * ((b[i] - s[i]).mean() / (b[i] - r[i]).mean() - 1)

    draws = [change(rng.integers(0, len(b), len(b))) for _ in range(N_BOOT)]
    return dict(avoided_ref=(b - r).mean(), avoided_alt=(b - s).mean(), mean_gain=change(np.arange(len(b))),
                lo=np.quantile(draws, 0.05), hi=np.quantile(draws, 0.95), es1_ref=es1(r), es1_alt=es1(s),
                tail_change=100 * (es1(s) / es1(r) - 1))


# ---------------------------------------------------------------------------------------------- network data
@lru_cache(maxsize=None)
def _cached(scenario: str, variant: str, seed: int):
    p = experiment.Parameters(climate_scenario=scenario, flood_protection=25, network_variant=variant, seed=seed)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets, _, _, links, exposure = experiment.load_tables(p)
    return assets, links, exposure


def _tables(scenario="ssp585", variant="observed", seed=0):
    """Asset, link and exposure tables (copies) of the base model or a network variant."""
    return tuple(t.copy() for t in _cached(scenario, variant, seed))


def network_stats(variant="observed", seed=0) -> dict:
    assets, links, exposure = _tables(variant=variant, seed=seed)
    x = exposure.drop_duplicates("asset_id").set_index("asset_id")
    value = assets.drop_duplicates("asset_id").set_index("asset_id").replacement_value.reindex(x.index).fillna(0)
    dep = experiment.supply_chain_dependence(links, value)
    eligible = np.maximum(x[1000], x["coastal_1000"]) > 0
    lk = links[links.tonnes > 0]
    share = lk.tonnes / lk.groupby("client").tonnes.transform("sum")
    product = assets.drop_duplicates("asset_id").set_index("asset_id")["product"].reindex(x.index).astype(str)
    mines = eligible & (product != "power") & ~product.str.contains("terminal")
    out = dict(rho=spearmanr(value[eligible], dep[eligible]).statistic,
               plant_suppliers=lk.groupby("client").supplier.nunique().median(),
               top_supplier_share=100 * share.groupby(lk.client).max().median(),
               max_clients=lk.groupby("supplier").client.nunique().max(), eligible=int(eligible.sum()))
    out["rho_mines"] = spearmanr(value[mines], dep[mines]).statistic
    return out


def protected(scenario: str, strategy: str, number: int = 0, budget: float = 0.0, seed: int = 0) -> set:
    """Assets protected by a strategy (the same selection as the simulations)."""
    assets, links, exposure = _tables(scenario)
    p = experiment.Parameters(climate_scenario=scenario, flood_protection=25, adaptation=strategy,
                              number_to_adapt=number, protection_budget_bn=budget, seed=seed)
    out = experiment.apply_adaptation(exposure.copy(), links, p, assets)
    return set(out.loc[out.flood_protection >= 1e6, "asset_id"])


# ---------------------------------------------------------------------------------------------- tables
def fmt(x, digits=2) -> str:
    s = f"{x:.{digits}f}"
    return "0." + "0" * digits if float(s) == 0 else s.replace("-", "$-$")


def signed(x) -> str:
    s = f"{x:+.1f}"
    return "0.0" if float(s) == 0 else s.replace("-", "$-$")


def build():
    rng = np.random.default_rng(1)
    rows, r28, r29 = [], [], []
    none = {sc: loss(base(sc)) for sc in SCENARIOS}
    for sc in SCENARIOS:
        lo, hi = mean_ci(none[sc], rng)
        for key, _ in STRATEGIES.values():
            rows.append(dict(scenario=sc, strategy=key, n=0, mean=none[sc].mean(), mean_lo=lo, mean_hi=hi,
                             es1=es1(none[sc])))
    r28.append(" & ".join(["None", "0"] + [fmt(v) for sc in SCENARIOS for v in (none[sc].mean(), es1(none[sc]))]))
    for st, (key, label) in STRATEGIES.items():
        for n in NUMBERS:
            cells = []
            for sc in SCENARIOS:
                after = loss(f"{base(sc)}_{st}_{n}").reindex(none[sc].index)
                lo, hi = mean_ci(after, rng)
                rows.append(dict(scenario=sc, strategy=key, n=n, mean=after.mean(), mean_lo=lo, mean_hi=hi, es1=es1(after)))
                cells += [fmt(after.mean()), fmt(es1(after))]
            r28.append(" & ".join([label if n == NUMBERS[0] else "", str(n)] + cells))
        r28.append("\\midrule")
    strategies = pd.DataFrame(rows)
    strategies.to_csv(paths.TABLES / "adaptation_strategies.csv", index=False)
    (paths.TABLES / "tableR5_strategies.tex").write_text(_rows(r28))

    budget_rows = []
    for b in BUDGETS:
        for st in BUDGET_STRATEGIES:
            cells = []
            for sc in SCENARIOS:
                after = loss(f"{base(sc)}_budget_{b}_{st}").reindex(none[sc].index)
                seeds = range(COUNT_SEEDS) if st == "random" else [0]
                count = np.mean([len(protected(sc, st, budget=b, seed=s)) for s in seeds])
                budget_rows.append(dict(scenario=sc, budget=b, strategy=st, avoided=(none[sc] - after).mean(),
                                        es1=es1(after), assets=count))
                cells += [fmt((none[sc] - after).mean()), fmt(es1(after)), f"{count:.0f}"]
            r29.append(" & ".join([str(b) if st == BUDGET_STRATEGIES[0] else "", STRATEGIES[st][1]] + cells))
        r29.append("\\midrule")
    budgets = pd.DataFrame(budget_rows)
    budgets.to_csv(paths.TABLES / "adaptation_budget.csv", index=False)
    (paths.TABLES / "tableR5_budget.tex").write_text(_rows(r29))

    gains, r32 = [], []
    for key, (label, b, pattern) in SETTINGS.items():
        n0 = loss(b)
        for n in [25, 50]:
            g = gain(n0, loss(pattern.format("exposure_value", n)), loss(pattern.format("exposure_value_dependence", n)), rng)
            gains.append(dict(setting=key, n=n, none_mean=n0.mean(), none_es1=es1(n0), **g))
            r32.append(" & ".join([label if n == 25 else "", fmt(n0.mean()) if n == 25 else "",
                                   fmt(es1(n0)) if n == 25 else "", str(n), fmt(g["avoided_ref"]),
                                   fmt(g["avoided_alt"]), signed(g["mean_gain"]), fmt(g["es1_ref"]),
                                   fmt(g["es1_alt"]), signed(g["tail_change"])]))
        r32.append("\\midrule")
    for sc in SCENARIOS:  # value budgets (text only)
        for b in BUDGETS:
            p = f"{base(sc)}_budget_{b}_"
            g = gain(none[sc], loss(p + "exposure_value"), loss(p + "exposure_value_dependence"), rng)
            gains.append(dict(setting=f"budget_{sc}", n=b, none_mean=none[sc].mean(), none_es1=es1(none[sc]), **g))
    gains = pd.DataFrame(gains)
    gains["tail_cut"] = -gains.tail_change
    gains.to_csv(paths.TABLES / "adaptation_supply_chain_gain.csv", index=False)
    (paths.TABLES / "tableR6_hypothetical.tex").write_text(_rows(r32))

    (paths.TABLES / "adaptation_numbers.tex").write_text(numbers(strategies, gains))
    return strategies, budgets, gains


def _rows(rows: list) -> str:
    if rows and rows[-1] == "\\midrule":
        rows = rows[:-1]
    return "\n".join(r if r == "\\midrule" else r + " \\\\" for r in rows) + "\n"


def numbers(strategies: pd.DataFrame, gains: pd.DataFrame) -> str:
    s = strategies[strategies.scenario == "ssp585"].set_index(["strategy", "n"])
    g = gains.set_index(["setting", "n"])
    obs = network_stats("observed")
    hubs = pd.DataFrame([network_stats("hub", seed) for seed in range(100)])
    swaps = [len(protected("ssp585", "exposure_value", n) - protected("ssp585", "exposure_value_dependence", n))
             for n in (25, 50)]
    own = -data.summary("ssp585_25_inventory_low_protection_own_loss_50")["mean"]
    systemic = -data.summary("ssp585_25_inventory_low_protection_systemic_loss_50")["mean"]
    none = s.loc[("random", 0)]
    words = {n: w for n, w in enumerate("zero one two three four five six seven eight nine ten".split())}
    hr = g.loc["hubs_rigid"]
    m = {
        "paEligible": f"{obs['eligible']}",
        "paNoneMean": f"{none['mean']:.1f}", "paNoneEsOne": f"{none['es1']:.1f}",
        "paRandomMean": f"{s.loc[('random', 50), 'mean']:.1f}", "paRandomEsOne": f"{s.loc[('random', 50), 'es1']:.1f}",
        "paExposureMean": f"{s.loc[('exposure', 50), 'mean']:.1f}",
        "paExposureEsOne": f"{s.loc[('exposure', 50), 'es1']:.1f}",
        "paRiskMean": f"{s.loc[('exposure_x_value', 50), 'mean']:.1f}",
        "paRiskEsOne": f"{s.loc[('exposure_x_value', 50), 'es1']:.1f}",
        "paRiskShareRemoved": f"{100 * (1 - s.loc[('exposure_x_value', 50), 'mean'] / none['mean']):.0f}",
        "paDegreeMean": f"{s.loc[('degree', 50), 'mean']:.1f}", "paDegreeEsOne": f"{s.loc[('degree', 50), 'es1']:.1f}",
        "paSwapMin": f"{min(swaps)}", "paSwapMax": f"{max(swaps)}",
        "paRho": f"{obs['rho']:.2f}", "paRhoMines": f"{obs.get('rho_mines', float('nan')):.2f}",
        "paPlantSuppliers": words.get(int(obs["plant_suppliers"]), f"{obs['plant_suppliers']:.0f}"),
        "paTopSupplierShare": f"{obs['top_supplier_share']:.0f}",
        "paOwnLossMean": f"{own:.2f}", "paSystemicMean": f"{systemic:.2f}",
        "paHubTopSupplierShare": f"{hubs.top_supplier_share.median():.0f}",
        "paHubMaxClients": f"{hubs.max_clients.median():.0f}", "paObsMaxClients": f"{obs['max_clients']}",
        "paHubRho": f"{hubs.rho.median():.2f}",
        "paRigidGainMax": f"{np.ceil(g.loc['rigid'].mean_gain.abs().max()):.0f}",
        "paHubRigidGainMin": f"{hr.mean_gain.min():.0f}", "paHubRigidGainMax": f"{hr.mean_gain.max():.0f}",
        "paHubRigidTailMin": f"{hr.tail_cut.min():.0f}", "paHubRigidTailMax": f"{hr.tail_cut.max():.0f}",
    }
    head = "% Generated by analysis/adaptation.py from the 10,000-seed results (do not edit).\n"
    return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    st, bu, ga = build()
    print(ga.round(2).to_string(index=False))
    print((paths.TABLES / "adaptation_numbers.tex").read_text())
