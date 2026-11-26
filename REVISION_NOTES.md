# Revision notes (revise & resubmit, November 2026)

Work done on the code for the revision, and what is still open. All changes are
on the branch `reproducibility` and have **not been committed**; `main` is
unchanged.

## Environment

- Conda environment `prisk` at `~/micromamba/envs/prisk` (Python 3.12.8,
  CLIMADA 6.1.0, numba 0.62.1), built from `environment.yml`.
- Jupyter kernel: `prisk`.
- Tests: `~/micromamba/envs/prisk/bin/python -m pytest` (82 tests, all passing); lint: `make lint` (ruff).

## 1. Reproducibility

- Repository restructured: `data/raw`, `data/processed`, `data/external`,
  `results/`, `config/`, `scripts/`, numbered notebooks. All file locations are
  defined in `src/prisk/paths.py`; no S3 URLs or working-directory assumptions.
- `README.md` follows the Social Science Data Editors template (data
  availability, licences, computational requirements, replication steps,
  exhibits); `data/README.md` documents the data.
- `Makefile` pipeline: `make data`, `event-set`, `calibrate`, `simulate`,
  `analyse`, `backtest`, `test`.
- `environment.yml` with versions that actually solve (the original pins
  conflicted with CLIMADA); `requirements.txt` aligned; `Dockerfile` (not yet
  built).
- EM-DAT removed from the repository (no redistribution allowed); manual
  download instructions in `data/README.md`. The file is still in the git
  history.
- Removed `grid_search_all_scenarios.xlsx` (unrelated project) and `tst.xlsx`.

## 2. Bugs fixed (each with a regression test in `tests/test_bug_fixes.py`)

Hazards:
- Cyclone damage parameters were swapped (negative damage; division by zero at 75 m/s).
- Cyclone dates lost the year: all cyclones fell in years 0–1.
- Flood simulator skipped seasonal thinning (~4.5× too many floods, no seasonality).
- Each return period simulated at rate 1/T instead of per bin (1/T_i − 1/T_{i+1}).
- 366-day flood calendar against 365-day kernel years.
- Cyclone flood window covered 4 instead of 5 days.

Supply chain:
- Lead times never applied (Python name mangling); transport delay never applied.
- Production rule double-counted the pipeline (phantom shortages with lead times).
- Overlapping shocks overwrote each other; partial-shock recovery started at 0;
  expired shocks skipped while iterating.
- Stale-order cancellation skipped every other order.
- Stable-production band check always true (`or` instead of `and`).
- Same-day events processed in arbitrary order; assets with two owners stepped twice.
- Day counter 1-based (last day of each year booked in the next year).
- Valuation paths were integer arrays (every booked amount truncated).

Valuation and notebooks:
- Discounting used (1 − r)^t; terminal value discounted two years too far.
- Valuation horizon hard-coded to 10 years.
- Coal terminals were built as coal mines.
- Protection standard read from the scenario instead of the present-day exposure.
- Cyclone protection (and adaptation) never passed to the assets.
- Random adaptation could select the same asset twice.
- Expected damage added downtime days to the damage fraction (insurance only).
- Bootstrap used a global variable instead of its argument.

## 3. Model changes (decided by the authors)

- Business disruption is lost **profit** (output × price × margin), not revenue.
- Over-production when demand is redirected from disrupted competitors counts
  as a gain (kept, documented).
- Coal mines have no minimum load (power plants keep 55%).
- Cyclone damage follows Emanuel (2011): threshold 25.7 m/s, half damage 74.7 m/s.

## 4. Cyclone event set (`scripts/build_tc_event_set.py`)

- Built from the latest IBTrACS release (v04r01, issued 2026-10-30): 455 North
  Indian Ocean storms of 1980–2025, 10 synthetic tracks each (5,005 tracks),
  CLIMADA perturbation with seed 54.
- Annual storm rates per category are estimated from the same storms (they were
  hard-coded before; the values are very close).
- Catalogue, rates and manifest in `data/processed/tc_event_set/`; full tracks
  rebuilt into `data/external/tc_tracks/`.

## 5. Cyclone–flood coupling (`src/prisk/flood/tc_coupling.py`, `scripts/calibrate_tc_flood.py`)

Fixed: reversed time window, storm genesis used instead of basin entry, every
high-discharge day counted as a flood, seasonal confounding, small samples, and
a simulator that did not match the calibration. Alpha is now seasonally
standardised (observed / expected flood onsets in cyclone windows, Gamma prior)
and the simulator normalises per basin. Mean alpha 1.91 → 1.22, maximum 10.0 → 3.3.
Maps: `notebooks/02_tc_flood_calibration.ipynb`.

## 6. Performance

- Compiled engine `src/prisk/engine.py` (numba), bit-for-bit identical to the
  object model in a deterministic configuration (`tests/test_engine.py`).
  The object model stays available: `Kernel.run(engine="reference")`.
- Notebook 10 moved into `src/prisk/experiment.py` (reproduces the old notebook
  exactly); parallel in-process runner `scripts/run_experiments.py`.
- Cyclone wind fields precomputed per asset set; CLIMADA imported only when needed.
- Memory: allocator fragmentation fixed; ≈ 0.7–1.7 GB per worker; default one
  worker per core, at most one per 2 GB of memory.

| | Original | Now |
|---|---|---|
| One run, one core | ≈ 90 s | ≈ 0.8 s (≈ 110×) |
| Throughput, all 28 cores | 0.011 runs/s (sequential) | 15 runs/s |
| 500 seeds × 7 experiments | ≈ 87 hours | ≈ 4–5 minutes |

## 7. Open items: status (2026-11-06)

*Items 1 (Table 4 scenario), 4 (adaptation scope) and 8, and finding A (cyclone
scaling), are superseded by section 8. Experiment names with `rcp26`/`rcp85` below
are now `ssp126`/`ssp585`.*

Estimates below come from 100 seeds per scenario. The metric is the paper's: the
exposure-weighted asset impact over the 445 assets in the supply chain.

1. **Protection levels:** done. Medium = 25-year, high = 100-year (from the
   manuscript footnote to Tables 1–2). `config/experiments.yaml` now lists every
   experiment in Tables 1–4. **Open:** the manuscript does not say which climate
   scenario Table 4 (inventory) uses, so those six entries are `null` and are skipped.
2. **Code quality:** done. The constants are run parameters with the old values as
   defaults (`model` block of the config; results unchanged). Removed
   `analysis_functions.py`, `FloodBasinSim` and `FloodEntitySim`. Added ruff
   (`make lint`, clean) and GitHub Actions CI (`.github/workflows/ci.yml`: lint and tests).
3. **Stale results:** done (`src/prisk/provenance.py`). Each experiment has a
   `manifest.json` that fingerprints the parameters, the code and the input files.
   The runner refuses to mix stale and current results; `--replace-stale` moves
   stale results to `results/stale/`. `make status` reports the state of each experiment.
4. **Adaptation of cyclone-only assets:** option added (`adaptation_scope: any`),
   default unchanged. 508–541 of the 847 assets are exposed only to cyclones
   (peak wind > 25.7 m/s in at least one track), but their *direct* losses are
   ≈ 0.37 bn USD, about 1% of total losses. Their 12–18% share of losses is
   supply-chain losses from flooded suppliers, which their own protection does not
   prevent. Sensitivity experiments `*_scope_any` are in the config. **Decision needed.**
5. **Zenodo:** prepared. `make archive` (`scripts/build_archive.py`) builds the
   inputs zip (including the IBTrACS release), the results zip and SHA256SUMS
   (≈ 165 MB of inputs) and refuses to run on stale or incomplete results.
   `.zenodo.json` holds the code metadata (authors and affiliations taken from the
   manuscript; add ORCIDs). The upload and the DOI need the authors' account.
6. **Downtime curve:** checked. It matches an empirical *power-plant* flood
   disruption function (30 days at 0.5 m, 365 days at about 1 m) but is applied to
   mines and terminals as well. Documented Indian cases are shorter (Tuticorin plant
   about 10 days, Dipka mine about 1 month). Business disruption is 14–17×
   replacement costs, almost all of it direct downtime at flood-exposed assets.
   Mean impact (present, 5-year protection): −0.28% with the published curve,
   −0.17% capped at 180 days, −0.10% capped at 90 days; the supply-chain share
   falls from 26% to 18%. The new parameters `flood_downtime_max_days` and
   `flood_downtime_scale` and the `*_downtime_cap_*` experiments are in the config.
   **Decision needed.**
7. **Coupling prior:** done for the calibration. Median α among cyclone-affected
   basins: k = 0.5 → 1.51, 1 → 1.34, 2 (default) → about 1.22, 5 → 1.09, 10 → 1.05
   (`make calibrate-sensitivity`, `data/processed/tc_coupling_sensitivity/`).
   Simulation experiments `*_coupling_prior_*` are in the config (new run
   parameter `tc_coupling`).
8. **Rerun:** waiting for the decisions in 1 (Table 4), 4, 6 and A below.
   About 50 experiments × 500 seeds ≈ 25 minutes.

### New findings

A. **Cyclones do not depend on the climate scenario.** `rcp_scenario` only selects
   the flood maps. The Knutson et al. (2020) frequency scaling the paper describes
   (median and 10th/90th percentile factors) is not implemented, so RCP2.6 and
   RCP8.5 have today's cyclone hazard.
B. **Loss magnitudes changed by a factor of about 50.** Mean portfolio impact:
   present, low protection −0.28% (manuscript −14.5%); RCP8.5, low −0.92% (−30.6%);
   RCP8.5, high −0.54% (−1.58%). Protection now cuts RCP8.5 losses by about 40%,
   not the >90% the paper reports. A likely cause: the protection standard is the
   *present* depth. With 100-year protection, 53 assets have no present-day
   100-year depth (so no protection) but flood under RCP8.5, and 233 of the 318
   assets that flood under RCP8.5 have an RCP8.5 100-year depth above their protection.
C. The model has 847 assets, 445 of which are in the supply chain (the paper's 445).

## 8. Decisions and changes of 2026-11-07

Decisions by the authors: loss magnitudes are dealt with later; implement the
Knutson cyclone scaling; keep the downtime curve and report caps as sensitivity
analysis; adapt flood-exposed assets only; Table 4 uses the high-emissions
scenario; drop the RCP labels; move away from notebooks.

- **Climate scenarios** are now `present`, `ssp126` and `ssp585` (run parameter
  `climate_scenario`; the parameter `rcp_scenario` and the RCP workbooks are gone).
- **Flood maps:** the source in Kerkhofs et al. (2025), which the manuscript
  cites, is the GIRI river-flood hazard model (CDRI / UNEP-GRID; Alfieri et al.):
  3 arcsec, return periods 2–1000 years, current climate plus SSP1-2.6 and
  SSP5-8.5 for **2051–2100** (one future period only). `scripts/extract_flood_depths.py`
  extracts the depths at every asset from the GIRI GeoServer (WCS) into
  `data/processed/flood_depths/flood_depths.csv` with a manifest. The depth is
  the maximum over pixels whose centre lies within 0.01° of the asset (circular
  buffer), which reproduces the present-day depths of the original workbook.
  - **Finding:** the original `supply-chain-rcp26.xlsx` and `-rcp85.xlsx` had the
    two future scenarios **swapped**. Wherever GIRI's SSP1-2.6 and SSP5-8.5
    depths differ, the old "RCP2.6" sheet holds GIRI's SSP5-8.5 depths and the
    old "RCP8.5" sheet holds SSP1-2.6: 328 assets, none of which match the original
    labels; the other 519 assets have identical depths in both scenarios. The
    present-day depths match the original workbook for all 847 assets. The two
    old workbooks have been removed (recoverable from git).
- **Cyclones:** frequency-only scaling of Knutson et al. (2020), converted to the
  1980–2025 baseline by Jewson (2021) as in CLIMADA, per category
  (`knutson_rate_multipliers`); forcing levels 2.6 and 8.5 for SSP1-2.6 and SSP5-8.5.
  Parameters `tc_target_year` (default 2075, the centre of the GIRI period) and
  `tc_percentile` (default median; sensitivity experiments use the 10th and 90th).
  SSP5-8.5 in 2075: storms of categories 0–3 −7.3%, categories 4–5 +7.2%.
- **Multiple future time points:** possible for cyclones (`tc_target_year`), but
  GIRI has a single future flood period, so floods cannot follow. **Open.**
- **Adaptation:** flood-exposed assets only; the `adaptation_scope` option and its
  experiments have been removed.
- **Config:** Tables 1–4 and the sensitivity analyses (downtime caps, coupling
  prior, Knutson percentiles) in `config/experiments.yaml`; Tables 3–4 use SSP5-8.5.
- **Removed (not used by the pipeline):** all notebooks, `scripts/legacy_papermill_script.py`,
  `src/prisk/portfolio`, the unused helpers in `utils.py` (which also no longer
  reads the HydroBASINS shapefile and two Excel files at import), the `analyse`
  and `backtest` make targets, papermill/ipykernel, `data/raw/power.xlsx`,
  `data/raw/Indian_firms.xlsx`, `data/raw/geo_data.xlsx` (raw inputs from which the
  supply-chain workbook was built by hand; no code uses them), the EM-DAT and
  Indian-states inputs, and `results/figures`. Everything is recoverable from git.
- **Still to build:** scripts that produce every table and figure of the paper
  from the results (with `prisk.provenance.check`), and the backtests (Fani,
  Hudhud) as scripts.

## 9. Full run and intermediate results (2026-11-07)

Decision: one future time point (floods GIRI 2051-2100; cyclones Knutson 2075).

- `make simulate`: 42 experiments x 500 seeds, all `current`, no failures, 893 s on 28 workers
  (log: `results/logs/full_run_2026-11-07.log`).
- Result generation is now scripted (`analysis/`, `make results`): Tables 1-4 and a
  sensitivity table as CSV + LaTeX, nine figures in the QuantMinds house style, and
  `results/tables/numbers.tex` with the key numbers as macros. Bootstrap intervals are
  percentile intervals (2,000 resamples) instead of the 40% subsampling of the old notebook.
- Slide deck `slides/main.tex` (`make slides`), same theme as the energy-shocks / QuantMinds decks.

Findings to discuss before writing up:

1. Loss level still about 50x below the submission (present, low protection: mean -0.29%,
   submission -14.5%). Deferred by the authors, but every other number depends on it.
2. Supply-chain share of the loss is 13-34% and roughly flat along the distribution; it does
   not rise with protection. The submission reported 40-60% in the tail (Table 2, Fig. tail-risk-relations).
3. Protection standards are defined on present-day depths, so under SSP1-2.6/SSP5-8.5 every
   protection level is overtopped more often: medium/high protection lose much of their effect
   (SSP5-8.5 mean: low -1.00%, medium -0.79%, high -0.64%).
4. Adaptation ranking holds: highest-degree-first beats exposure-first and random
   (100 assets: -0.34% vs -0.70% / -0.69%; 200 assets: ~0).
5. Inventories change losses by a few percent only (5 vs 50 days).
6. Sensitivity: flood downtime cap dominates (90-day cap: mean -61% to -67%); coupling prior
   and Knutson percentile move results by < 4%, within Monte Carlo noise.
7. Tail statistics: the 1% tail is 5 runs; consider more seeds for Q1/ES1.

## 10. Asset valuation (2026-11-07)

Finding: the asset values (the denominator of every loss) were about 100x too high.
The simulation's production units are arbitrary (workbook capacity, +10 if below 10,
x100, Leontief-calibrated), and revenue was production x 45 x 8,760 h with a 20% margin,
valued at 5%. A 210 MW plant was worth $34.8bn against a replacement value of $365M;
the supply-chain portfolio $11.1 trillion against $109bn. Capital damage was therefore
negligible (0.015 of 0.29 percentage points). The firm-level prices, margins and discount
rates in the workbook are uniform placeholders and are not used.

Decision (authors): replace with the most realistic choice, including the disruption-loss
definition and the discount rate. Implemented (`prisk.experiment.valuation`, parameters in
the `model` block of `config/experiments.yaml`, with sources):

- Revenue from GEM capacity and Indian FY2023-24 benchmarks, independent of the simulation
  units: power MW x 68% PLF x 8,760 h x INR 4.6/kWh; mines Mt/yr x 51% (national output /
  modelled capacity) x INR 1,540/t; terminals 7 Mt/yr x INR 187/t (no terminal capacities
  in the workbook); INR 83/USD.
- Value = discounted EBITDA (power 27%, mines 30%, terminals 55%) over 10 years plus a
  perpetuity, at a 10% nominal discount rate (CERC financing norms; coal risk premium).
- A day of lost output costs the contribution margin (revenue minus avoided variable cost):
  power 40% (two-part tariff: capacity charge lost, fuel avoided), mines 60%, terminals 80%.
  New asset argument `disruption_margin`; the cash-flow margin still sets the value.
- Result: 210 MW plant $206M (0.56 x replacement value); supply-chain portfolio $101bn.
- Replacement values (were capacity x $1.74M for every asset, per MW and per Mt/yr alike):
  power INR 9 crore/MW (National Electricity Plan 8.34 at 2021-22 prices; recent projects
  8.5-10), mines INR 244 crore per Mt/yr (CIL sanctions FY2023-24); terminals unchanged.
  Value / replacement value: power 0.90, mines 1.06, terminals 0.55.
- Follow-ups: terminal capacities (GEM terminal tracker); check the benchmark numbers
  against the annual reports (NTPC fuel cost share, CIL margins).

## 11. Quality of the supply-chain attribution (2026-11-07)

`scripts/diagnose_supply_chain.py` runs every seed twice on the same hazard events:
linked, and with the supply-chain links removed (new parameter `supply_chain_links`;
every asset then sells its output to final demand). A third, noise-free check compares
booked business disruption with the actual output gap to a hazard-free run.

- Network in equilibrium: without hazards every loss is exactly 0.
- Direct accounting is exact: isolated runs book what they lose (within 1%).
- Linked vs isolated (300 seeds; new valuation): network effect present 0.29% vs label
  0.27%; SSP5-8.5 1.00% vs 0.93%; worst 5% likewise; correlation 1.00. This test is partly
  circular (both runs book through the same rules).
- Actual output gap (SSP5-8.5, 8 seeds, no demand noise, $M per run): network effect 880,
  label 1,027 (+17%). Power plants: booked = actual, and they never over-produce. Mines:
  lose 3,213 of sales while clients are down or short, then over-produce 2,243 when the
  clients restock (net 970); the labels book 1,178. Catch-up is not booked (the client is no
  longer "disrupted" and the deviation is outside the 5% band), and neither are lower sales
  while a recovered plant draws down the coal it accumulated during its outage. (The network
  has only mine -> plant and terminal -> plant links; terminals have no suppliers.)
- Mines carry 85% of the supply-chain loss, almost all downstream: a mine stops producing
  when its plants stop ordering because its output store holds 1.2 days of production
  (real pithead stocks hold weeks to months).
- Proposed: book every deviation from stable production outside the band (no client flag),
  so catch-up and second-order shocks count; report the counterfactual (linked - isolated)
  as the headline supply-chain contribution.

## 12. Rerouting, substitution and recovery (2026-11-07)

Referee 1 (points 3-4): the Leontief assumption precludes substitution between suppliers;
"flexible rewiring" is realistic after rare shocks; behaviour should be backed by data.
Referee 2: alternative network configurations; disruption duration drives indirect losses.
Authors: also find out what it takes for supply-chain losses to reach about half of the total,
as in the submission.

What the submitted model does (unchanged as the main specification):
- Plants order only from their own suppliers, split equally over those that are not
  disrupted. A supplier counts as disrupted until it is *fully* recovered, so a recovering
  mine gets no orders even when it could already deliver most of its coal; this is worse
  than fixed supply contracts (analysis/toy.py: 31 vs 7 lost plant-days).
- Inputs are keyed by GEM product label: 77 of 150 plants have suppliers with 2-4 labels
  (subbituminous, lignite, imported "terminal coal", "(-, -)") and need each in fixed
  proportion. Only suppliers with the same label substitute.
- No new suppliers: 48 plants have a single supplier (median plant: 63 mines/terminals
  within 300 km).
- Mines cut output when a client stops ordering; capacity recovers linearly after a hazard.

New settings (compiled engine; defaults = submitted behaviour; reference engine refuses
non-default rerouting; tests/test_rerouting.py):
- `rerouting`: none (supply contracts: each supplier delivers at most its share; the FSA
  annual contracted quantity) | equal (submitted) | capacity (split by available capacity).
- `input_substitution`: grade (submitted) | domestic | full.
- `backup_radius_km`, `backup_count`, `switch_delay`, `switch_threshold`,
  `backup_transport_days`: after N days with input stock below half the target, plants
  also order from the nearest unlinked mines/terminals of that input (competing with
  their own buyers; capacity limited by the 20% headroom).
- `surplus_outlet`: share of the offtake lost to a disrupted client sold elsewhere
  (e-auction, other buyers).
- `*_recovery_delay`: share of the downtime without output before the linear recovery.
  **Mines default 0.5** (flooded pits are dewatered before production restarts; was 0);
  power plants already have no output below their 55% minimum load.
- `supply_chain_links: false`: counterfactual without links. The supply-chain contribution
  is now measured as loss(linked) - loss(isolated) on the same hazard events, paired per
  seed (`analysis.data.network_effect`); the model's labels overstate it (section 11).

Experiments (SSP5-8.5, low protection, plus counterfactuals): rerouting none/capacity,
backups 300 km after 14 days and 1,000 km after 3 days, domestic/full substitution,
outlet 50/100%, frictional and flexible bundles, mine recovery linear/step, and an
upper bound (contracts, 5 days of coal, no catch-up, step recovery). Tables
`tableS_behaviour`, `tableS_replacement_value`; figures `rerouting_mechanics`,
`behaviour_rerouting`, `behaviour_bounds`, `replacement_value`.

## 13. Rail network (2026-11-07)

Co-authors: leaving out the delivery network (mostly rail) is unrealistic. Implemented as a
flood-closure module (`rail_network`, off by default until reviewed):

- `scripts/build_rail_network.py` (`make rail`): Geofabrik India extract (md5 checked), ways
  railway=rail incl. sidings -> graph (131,000 km of track; 490 fragments within 1 km joined to
  the main network). Shortest route of all 903 supply links and 110,000 plant x mine/terminal
  pairs within 1,000 km (backup candidates); basins crossed (HydroBASINS level 6, the flood
  model's basins); points every 5 km (for cyclones later). Links shorter than 25 km or with an
  asset more than 25 km from the network are local (pithead conveyor/MGR, road): 222 + 8.
  673 links by mainline rail; median haul 385 km, circuity 1.44, median 5 basins crossed.
  1% of routes have circuity > 4.7 (likely OSM gaps > 1 km).
- `src/prisk/rail.py`: a flood of return period >= `rail_flood_protection` (default 50, Indian
  Railways design flood for bridges; to verify) in a crossed basin closes the route for
  `rail_closure_days` (default 10; to source). Compiled engine: shipments on a closed link wait;
  the order split treats the supplier as unavailable (contracts keep ordering).
- First results (SSP5-8.5, 8 seeds): with 25 days of coal, closures are absorbed (business
  disruption unchanged); with contracts, 5 days of coal and 30-day closures, plant shortages
  triple. Experiments `*_rail*` in the config; table rows "Rail network".
- Tail: the six hub mines (> 10 clients, Singrauli) have no river-flood exposure, so they never
  drive the tail; rail is the pathway by which floods reach their deliveries.
- Next: cyclone closures (wind along the route points), closure length by return period,
  sources for protection and duration.

## 14. Supply-chain assets only; full run (2026-11-07)

- `supply_chain_only` (default true): only the 445 clients and suppliers of supply-chain links
  are simulated. The other 402 assets have no links, did not enter the portfolio metric and only
  fed the firm-level results (unused); run time about halves. Backup suppliers now come from
  supply-chain mines not linked to the plant (every plant keeps >= 5 candidates).
- Local rail example (`analysis/rail_example.py`, slides): Sri Damodaram Sanjeevaiah TPS
  (800 MW, Krishnapatnam). A 50-year flood in the Godavari-delta basin closes the coal links
  of 10 plants (5 lose all rail suppliers); with 25 days of coal a 10-day closure costs
  nothing, with 5 days of coal 6.8 days of output, 19.7 if the closure lasts 30 days.
- Full run: 10,000 seeds per experiment (69 experiments, ~690,000 runs), then tables, figures,
  tail diagnostics and slides (log: results/logs/full_10000_2026-11-07.log).
- Known limitation: rail closures are triggered by the return period of basin floods, which
  does not change with the climate scenario (flood depths at assets do).

## 15. Partial deliveries are backordered (2026-11-07)

In the submitted model a supplier that could not meet an order in full shipped
what it had in stock and closed the order: the rest was lost. A supplier coming
back after a disruption (stock empty, demand forecast near zero after weeks
without orders) therefore shipped almost nothing on alternate days, and its
clients' output oscillated between full and partial output for weeks (visible
in the rerouting example, `analysis/toy.py`). Now the shipped part becomes a
separate fulfilled order and the rest stays on order until it can be shipped or
is cancelled after 5 days, as any other open order. Implemented identically in
the compiled engine (`engine.py`, step 7) and the reference model
(`Asset.affirm_need`); the engine-identity tests pass. All results were
deleted on 2026-11-07 and are regenerated with this change.

## 16. Input weights and seasonality (2026-11-07)

**Seasonality.** Coal stocks at Indian plants follow a yearly cycle: built up in
January-March (mines' year-end push), drawn down in the monsoon (June-September:
open-cast pits flood, output falls), lowest around September-October (CEA's
monthly stock norms are lowest in September: 12 days pithead, 20 non-pithead,
against 17 and 26 in February-March). Floods hit in the same months, so constant
stocks overstate the buffer when it matters. Implemented (`prisk.seasonality`,
`seasonal_demand`, `monsoon_mine_output`):

* final demand of every asset is multiplied by d(t), monthly coal consumption
  relative to its annual mean (0.88 in September to 1.11 in March). Final demand
  drives output through the Leontief calibration, so every asset's normal
  output becomes x d(t): recipes unchanged, network balanced day by day;
* mine output in June-September is capped at p(t) times normal output, p the
  monthly production relative to its annual mean (0.79-0.92; no spare capacity
  in the monsoon);
* losses are booked against the seasonal normal output (stable level x
  min(d, cap)), so seasonal swings are not losses.

Data: Ministry of Coal, Energy Cell Annual Report 2023-24, Figures 2.9 and 2.11
(monthly production and consumption, FY2022-23 and FY2023-24; values read off
the charts, see data/raw/seasonality/README.md). Day 0 is 1 January, as in the
flood and cyclone models. The engine now also records each plant's daily input
stock (`input_stock_history`).

**Input weights.** The submitted recipes (0.1 split equally over a plant's
suppliers, in arbitrary production units) asked the modelled mines for more
coal than they produce; the Leontief calibration then raised mine output to the
network's needs (mine output +63% in total, 111 of 274 mines with no buyers
outside the network). Physically the 150 plants burn about 246 Mt/yr
(MW x 68% load x 0.68 t/MWh), while their 274 mines produce about 669 Mt/yr
(51% utilisation) plus 147 Mt through 21 terminals: most coal goes to buyers
outside the modelled network. Decision (2026-11-07, authors): treat the modelled
network as the whole market, so that supply-chain losses are proportional to real
ones: `input_weights: full` (base case) sends every supplier's whole output to its
modelled clients, split in proportion to the clients' coal need (MW x load x
specific coal consumption); a plant's coal mix is what its suppliers deliver.
Supplier output is in tonnes (1 model unit = 100 t), so coal from different
suppliers adds up in a plant's stock (before, small mines got +10 in the
arbitrary units). `input_weights: open` (robustness) splits each
plant's need over its suppliers in proportion to their output, never above a
supplier's output (iterative allocation, `allocate_shipments`); a supplier's
remaining output is final demand (other buyers). 35 suppliers are fully
committed; 28 plants get less than their full need from modelled suppliers
(19 Mt in total, 8%) and have correspondingly smaller recipes.

**Orders follow the input weights.** Plants split their orders over their
suppliers by the suppliers' contracted shares (recipes) times availability
(capacity rule) or over the available ones (equal rule); before, every
supplier got the same share, so the calibrated weights did not reach the
orders. With equal recipes the split is unchanged (shares are recipes relative
to the largest in the slot, i.e. exactly 1), so the submitted setup and the
engine-identity tests are unaffected. A backup supplier counts as much as an
average own supplier.

**No-hazard check** (3 years, demand noise, base case): booked losses
USD 3.1M (0.003% of portfolio value), against USD 36M with seasonality and the
submitted weights, and USD 66M with physical weights but orders split equally.
Plant stocks fall from 28.6 days (normal burn) to 26.8 in September; 0.7% of
plants below 7 days. The cycle is weaker than observed (most mines can ration
their other buyers), so the effect of seasonality is a lower bound.

Robustness experiments: no seasons, seasonal demand without the monsoon cap,
equal input weights (without seasons); `behaviour_submitted` now also uses the
submitted weights and no seasons.

With `full` weights (200 runs, SSP5-8.5, low protection): supply-chain loss 0.57% of
value without seasons (8% of the total, 27% of business disruption), 0.96% with
seasons, of which about 0.27% is the monsoon shortage that also occurs without
hazards (average plant stock 28.5 days in May, 20.3 in September; 14% of plants
below 7 days in September). Open question: measure losses against the same run
without hazards (the observed load factors behind the asset values already
include normal-year shortages).

## 17. Capital damage, business disruption and recovery: documented evidence (2026-11-07)

Business disruption as a share of documented flood losses (slides "Capital damage
or lost output?" and "Recovery after a flood"):

| Source | Scope | Business disruption share |
|---|---|---|
| World Bank (2012), *Thai Flood 2011: Rapid Assessment for Resilient Recovery and Reconstruction Planning*, Overview, Table 1 | Electricity: damage THB 3,186M, losses 5,716M | 64% |
| same | Manufacturing: damage 513,881M, losses 493,258M | 49% |
| same | All sectors: damage 630,354M, losses 795,191M | 56% |
| Government of Kerala (2018), *Post Disaster Needs Assessment*, Table 1 | All sectors: damage INR 10,557 cr, losses 16,163 cr (water and sanitation 35%, agriculture 58%) | 60% |
| Abe & Adriaens (2025), *Int. J. Disaster Risk Science* 16(3), doi:10.1007/s13753-025-00638-1 | Modelled corporate flood risk, Asian facilities (about 60% property damage) | about 40% |
| Allianz Commercial (2026), BI claims analysis 2021-25 (7,888 claims, EUR 6.74bn) | Average BI claim about 70% above the average property claim | -- |
| Coal Age (2011); AMS 98th Annual Meeting (2018) abstract on mine dewatering | Queensland 2010-11: 85% of coal mines restricted or stopped, about AUD 1bn of output lost early on, pits dewatered for months, 75% of pre-flood output by May 2011 | mostly lost output |

Model (no links, SSP5-8.5, low protection, 40 runs): business disruption 25% of the
loss with linear recovery (power 24%, mines 33%, terminals 13%), 32% with the step
recovery below. Per flood at a power plant: 14% of replacement value destroyed,
261 days of downtime (mean; median 365); replacement value is about 8 years of
contribution margin. Next step: damage curves for power plants and mines from
the literature.

**Recovery.** HAZUS flood model (Scawthorn et al. 2006, *Natural Hazards Review*
7(2)): income is lost for the whole restoration time (clean-up, repair,
inspections, contractor availability), restoration time grows with depth.
Prairie Creek Generating Station (Iowa, 238 MW coal; Power Engineering 2009):
flooded June 2008, switchgear, transformers, generators and motors damaged
(USD 152M), boilers and units back one by one in February 2009. Base case now:
power plants and terminals produce nothing until restored
(`power_recovery_delay = terminal_recovery_delay = 1`); mines unchanged (no
output for half the downtime, then linear; Queensland). Linear recovery for
plants and terminals is a robustness experiment (`*_power_recovery_linear`);
the submitted bundle keeps linear recovery.

**Damage curves (2026-11-07).** The model's flood damage curve (`damage` column of
data/raw/damage_curves.xlsx: 8.2% of replacement value at 1 m, 16.4% at 2 m, 29.2% at
3 m, 30% from 3.05 m) is the FEMA (2013) Hazus power-plant curve, identical for small,
medium and large plants and adopted for coal, gas and oil plants worldwide by
Miyamoto International (2019): curves F1.1-F1.4 of the Physical Vulnerability Database
for Critical Infrastructure (Nirandjan et al. 2024, NHESS 24; Zenodo 13889558), saved in
data/raw/vulnerability/. Same values to three decimals (largest difference 0.0005). No published curve for coal
mines or terminals: they use the same curve (a gap to state in the paper). Steeper
generic curves exist (Huizinga et al. 2017 industrial, Asia: 28% at 0.5 m; Kok et al.
2005 energy systems: 49% at 1 m) and would raise capital damage.

Like-for-like comparison: damage-and-loss "losses" include supply-chain effects, so
they compare with the linked model. Business disruption share of the loss
(100 runs, SSP5-8.5, low protection, step recovery, full-network weights, seasons):
33% without links, 43.5% with links (about 42% without the no-hazard monsoon
shortage), against 40-64% in the documented events. The model sits at the low end of
the documented range; no change to the damage curves.

**Downtime, catch-up and replacement value (2026-11-07, authors' decisions).**

* Downtime follows the Hazus flood model (`downtime_curve: hazus`): restoration time by
  depth and occupancy, FEMA (2022), *Hazus Flood Model Technical Manual 5.1*, Section
  6.2.2.1 and Tables 6-7 (COM4) and 6-14 (IND4; corrected 2026-11-20, was cited as 6-11); restoration time includes repair,
  clean-up, inspections, permits and contractor delays; income is lost for the whole
  restoration time (Equation 6-3). Occupancy from SIC codes (FEMA 2017, *Hazus Tsunami
  Model Technical Guidance*, Table 3.6): power plants (SIC 49, electric services) and
  terminals (SIC 44, water transportation) are COM4: 480 / 630 / 720 / 900 days for
  0-4 / 4-8 / 8-12 / >12 ft; coal mines (SIC 12) are IND4: 540 / 690 / 780 / 900 days.
  Depth is depth above protection. Power plants keep running below 1.22 m, the
  functionality threshold of the FEMA (2013) power-plant curve (damage still booked).
  Hazus recapture factors are not applied (electricity cannot be recaptured; coal is
  replaced, see next point). `flood_downtime_max_days` now 900 (caps 180 and 90 remain
  sensitivity experiments). The submitted curve (365 days from 1.05 m) is
  `downtime_curve: submitted` (robustness experiment and the submitted bundle).
* No credit for catch-up output (`catch_up_credit: false`): a mine or terminal whose
  restocking client takes more than its normal offtake books no gain; the coal has
  been replaced by other supply in the meantime. Losses while a client is down still count.
* Mines: no output while the pit is dewatered (half the downtime), then a linear ramp
  (unchanged; Queensland 2010-11).
* Power plant replacement value INR 8.34 crore/MW (National Electricity Plan, 2021-22
  prices; was 9.0).

Result (100 runs, SSP5-8.5, low protection, % of portfolio value): capital damage
4.41, business disruption 3.30 without links and 5.89 with links. Business disruption
share 43% without links, 57% with links (56% without the no-hazard monsoon shortage of
0.36), against 40-64% documented. Total loss 10.3% (7.7% without links); supply-chain
share 25% of the total (about 22% without the no-hazard shortage), 45% of business
disruption. New robustness experiments: `*_downtime_submitted`, `*_no_threshold` (plants
stop at any depth), `*_catch_up_credit`, each with a counterfactual where needed.

## 18. Slide deck restructured; calibration section (2026-11-07)

The deck (`slides/main.tex`, 72 slides) now runs: introduction; case and data;
methods (one slide per mechanism with its source and an illustration: a simulated
day, floods, cyclones, capital damage, Hazus downtime, expected flood impact by
asset, recovery, production and input weights, inventories, rerouting rules,
seasons, rail closures, valuation, the counterfactual); calibration; results;
robustness (overview and one slide per check, `analysis.tables.ROBUSTNESS`);
what changed; open issues; references. Result slides show a placeholder until the
full run (`\qmfig`, `\val`); every number is generated.

Calibration (`analysis/calibration.py`, `make calibration`; Monte Carlo: 100 runs
of 3 years, present climate, medium protection; hazards alone: 1,000 years in
25-year blocks):

* coal burnt by plants follows the Ministry of Coal consumption profile (input);
* mine output reproduces the monsoon dip but not the year-end push in March
  (model 1.09 of the annual mean, observed 1.43) and peaks in October when plants
  restock (1.18 vs 0.91): model mines hold no pithead stock (a check, not fitted);
* plant stocks fall from 28.4 days in May to 20.2 in September (5-95%: 19.5-20.4),
  the CEA September norm for non-pithead plants; 15% of plants below 7 days;
* 76% of simulated floods start in June-September, against 77% of the 199 EM-DAT
  floods in India (2000-2024), month by month within or near the 25-year block range;
* cyclone rates by category and months match IBTrACS 1980-2025 (by construction).

A state-by-state flood count against EM-DAT was dropped: every basin floods at the
return-period rates by definition, so the count only reflects the number of basins
per state; regional differences come from the GIRI depths (map of expected annual
flood damage and downtime per asset).

New maps: coal flows per link (tonnes), expected annual flood damage and downtime
per asset, median September stock per plant; and, after the full run, loss per
asset and loss by state (direct and supply chain). The rail example now replays
without seasons and shows 7-day averages (daily output is lumpy when a plant runs
on backup deliveries).

## 19. Rail in the base case; loss decomposition; tail and policy sections (2026-11-07)

* **Rail closures are part of the base case** (`rail_network: true`; 50-year line
  design flood, 10-day closures; sources still needed). The supply-chain loss is
  split with paired counterfactuals on the same hazard events:
  direct = run without links; supply chain, commercial = run without rail minus run
  without links; supply chain, rail = base minus run without rail
  (`analysis.data.decomposition`, `table2b_decomposition`, figure `loss_decomposition`,
  macros `\dec<Part><Scenario><Protection>`). New twins for the whole main grid:
  `<scenario>_<protection>_protection_norail` and the missing `_isolated` ones (101
  experiments). Rail robustness: no closures, lines protected to 25 or 100 years,
  30-day closures. On a 3-run test (SSP5-8.5, low) rail was about 1% of the
  supply-chain loss at the 25-day stock norm.
* **Tail risk section**: metrics (VaR, ES, tail ratio), tail composition, what drives
  the worst 1% of runs by state (`tail_drivers`), asset-level tail scatter
  (`asset_tail_scatter`), owners' mean vs worst-1% loss (`firm_tail`, firm results now
  consolidated too: `store.update(name, kind="firm")`), critical nodes with the
  exposure-vs-degree scatter (data only).
* **Adaptation and policy section**: policy levers (asset protection by random /
  exposure / degree targeting, coal stock norms, rail line protection, supplier
  flexibility), a map of the assets each targeting rule protects (100 assets, 53
  chosen by both), adaptation and inventory results, rail and supplier tables.
* **Asset-level scatter plots**: direct vs supply-chain loss and supply-chain loss vs
  degree per asset (`asset_losses_scatter`).
* **Calibration figures show Monte Carlo paths**: one weekly line per simulated year
  (100 runs x 2 years after start-up), median in bold.
* Fixed: `figures._asset_losses` had the sign of the losses reversed.

## 20. Rail sources; normal-year shortages; referee section (2026-11-07)

* **Normal-year monsoon shortage** (no hazards: about 0.3% of portfolio value over
  10 years): not captured separately (authors' decision: the effect is small).
* **Rail closure parameters, sources.** Design flood 50 years: RDSO, Indian Railway
  Standard Code of Practice for the Design of Sub-structures and Foundations of
  Bridges, para 4.2.2 (design discharge for a 50-year flood; the Chief Bridge
  Engineer may raise it for important lines). Closure length 10 days, within the
  documented range: Kerala, August 2018, about 5 days (services suspended 16 August,
  most routes restored by 21 August); Northeast India, August 2017 (Katihar
  division), about 17 days for freight (12 to 29 August), passenger trains from
  3 September; Lumding-Badarpur hill section, 2022, about 2 months (breaches at more
  than 60 places, freight back on 12 July); Dutch network, flooding disruptions 8 days
  on average (rijdendetreinen.nl). New variant `ssp585_low_protection_rail_closure_5`
  (102 experiments). Cyclone closures of rail lines (e.g. Fani 2019) not modelled.
* **Referee section in the deck**: overview and one slide per point (referee 1:
  4 points; referee 2: 12 points), with status (addressed / partly / open), what the
  revision does and what is still to do. Open items: link provenance and truncation
  (1.2), shares of A in the SI (1.3), sector scope and Fani/Hudhud backtests (1.4),
  topology rewiring (2.1), adaptation costs (2.2), cyclone downtime basis (2.3),
  replay of a documented coal disruption (2.4), discussion of transmission (2.5),
  manuscript text points (2.6-2.12).
* The full run has not been started (authors: not yet).

## 21. Mine output through the year: dynamic recipes and pithead stocks (2026-11-07)

Model mines produced to order, so their output followed plant demand: no year-end
push in March (1.09 of the annual mean vs 1.43 observed) and a restocking peak in
October (1.18 vs 0.91). Ministry of Coal data (production, consumption, imports;
Energy Cell Annual Report 2023-24, Figures 2.9, 2.11, 2.14): the import share is
nearly constant (18-24%), and production minus domestic demand is -6 Mt per month
from April to September and +10 to +26 Mt in January-March: a pithead stock cycle.

* `dynamic_recipes` (option, off): plants' coal per unit of generation p(t)/d(t).
  Mine output follows production except March (capped at 1.19 by the 20% spare
  capacity); plant stocks lose the monsoon drawdown and show a false shortage in
  March (5% of plants below 7 days). Not used.
* `pithead_stocks` (option; base-case switch pending the authors' decision): mines
  produce to sales plus a seasonal pithead stock target (cumulative production minus
  domestic demand over the fiscal year, minimum 35 days of output, about Coal India's
  August level; CRISIL: about 157 Mt in early March, 76 Mt in August 2026), may
  produce up to 1.45 times normal (March peak 1.43), and dispatch at most
  1.10 x p(t) per day in June-September (Coal India offtake / production, August and
  September 2023: 1.13 and 1.07). Calibration (100 runs): mine output 1.34 in March
  (1.43 observed), 0.92 in October (0.91); plant burn 0.88 in September (0.87); plant
  stocks 26.3 days in September (above the CEA norm of 20). With a dispatch cap of
  1.00 the drawdown reaches 20 days but plant burn falls to 0.83 (below consumption).
  The coal-month calibration figure uses pithead stocks.

## 22. Cyclone downtime and cyclone closures of ports and rail (2026-11-07)

Backtest (`analysis.calibration.cyclone_backtest`, table on the calibration slides):
observed tracks of Hudhud 2014, Fani 2019 and Biparjoy 2023 through the model's ER11
wind field at the affected assets.

* Plants: Hudhud gives 49.5 m/s and 8 days at NTPC Simhadri; documented: restart
  possible after 4 days, full output about 18 days later (the grid could not take the
  power). The wind curve is kept.
* Ports: documented closures under cyclone warnings, whatever the wind: Visakhapatnam
  about 4 days (Hudhud), Mundra and Kandla 4-5 days (Biparjoy, 13-17 June 2023),
  Paradip and Dhamra shut (Fani). The model gave 0-2 days at 25-32 m/s. New rule:
  terminals close for at least `port_cyclone_closure_days` = 4 when the wind reaches
  17.5 m/s (IMD cyclonic storm, 34 kt). Cyclone events are now sent to assets from
  17.5 m/s (no effect on other assets: damage and downtime start at 25.7 m/s).
* Rail: routes through a basin a cyclone of category 1+ enters close for 3 days
  (`rail_cyclone_closures`; Fani 2019: 85 of 138 cancelled trains back within about
  2 days of landfall; Biparjoy: 99 trains cancelled). Present climate, low protection,
  20 runs: 1.77 closure days per link and year from floods, 2.07 with cyclones (15%).
* Robustness: `ssp585_low_protection_no_port_closures` (with counterfactual),
  `ssp585_low_protection_no_cyclone_rail` (105 experiments).

## 23. Full run (2026-11-07/08)

109 experiments x 10,000 runs (1.09 million), in three stages (500, 2,000, 10,000;
`scratchpad/stage.sh`, logs results/logs/stage_*.log), no failed runs, all
experiments current. Base case: pithead stocks on (dispatch cap 1.10), rail flood and
cyclone closures, port closures, Hazus downtime, whole-network input weights, seasons.
Key results (SSP5-8.5, low protection unless stated; % of portfolio value over 10 years):

* Mean loss: present 3.06 / 0.79 / 0.37 (low / medium / high protection); SSP1-2.6
  8.36 / 6.82 / 5.40; SSP5-8.5 9.89 / 8.24 / 7.00. Worst 1% (ES99): 15.6 (SSP5-8.5, low).
* Decomposition: capital 4.46, own downtime 3.39, supply chain commercial 2.03, rail
  0.01 (worst 5%: 6.48, 4.74, 3.08, 0.01). Supply chain 21% of the loss (22% in the
  worst 5%), 38% of business disruption; present climate 23% (29% in the worst 1%).
  Rail closures are absorbed by coal stocks (0-4% of the supply-chain loss).
* Tail ratio (ES95/mean): supply chain 1.63, direct 1.44.
* Adaptation, 100 assets: mean 4.70 (random), 4.05 (exposure), 3.50 (degree); worst 1%
  8.98, 8.52, 6.03: network-informed protection is best, most of all in the tail.
* Supply-chain share under robustness checks: 5 days of coal 47%, 50 days 19%; upper
  bound 43%; rigid 40%, flexible 7%; nothing / everything sold elsewhere 32% / 9%; no
  new suppliers 27%; no pithead stocks 25%; tight monsoon 24%; equal / open input
  weights 12% / 7%; submitted downtime 14%; linear plant recovery 14%; downtime caps
  180 / 90 days 9% / 5%; replacement values x0.25 31%, x1.5 17%. Rail, cyclone
  closures, seasons, grades, order split and hazard sensitivities: 19-21%.

## 24. Alternative networks (referee 2.1) and who is adapted (referee 2.2) (2026-11-08)

**Alternative networks** (`src/prisk/network.py`, tests in `tests/test_network.py`). The assets do
not change (location, capacity, exposure, value; same 445-asset portfolio); only who supplies whom.
Each run draws network `seed % 100` of an ensemble (parameters `network_variant`,
`network_fraction`, `network_draws`), so experiments with the same seeds run on the same networks
and hazard events and can be compared network by network. Input weights and the degree ranking are
recomputed on each network; backups and rail routes follow the new links (every new link has a
route in `data/processed/rail/routes.parquet`).

* `rewired`: double-edge swaps within a coal grade, both new links in the same distance band
  (0/25/50/100/200/400/700/1000 km) and with a route. Keeps every out- and in-degree, every plant's
  grade mix and the distance distribution. Only 24% of links change: the reconstruction is made of
  blocks (plants linked to the mines of one Coal India subsidiary; 150 plants have 112 distinct
  supplier sets), so geography pins most links.
* `rewired_coarse`: the same with local / regional / long bands (25 / 400 km): 58% of links change,
  median link distance 131 -> 269 km. Unconstrained swaps would change 90% but put the median at
  ~510 km and remove pithead links (not used).
* `drop` (25% of links removed, no asset loses its last link) and `add` (25% more links: a plant
  gets a supplier of a grade it already buys, drawn to follow the observed distance-band shares).
* Reciprocity is zero by construction (coal flows from mines/terminals to plants), so it is not a
  statistic to preserve.
* 16 experiments (`ssp585_low_protection_network_*`: each variant without adaptation and with
  random / exposure / degree protection of 100 assets); counterfactual `ssp585_low_protection_isolated`.

Test run, 500 seeds per experiment (`results/logs/network_500.log`, 8,000 runs, no failures;
SSP5-8.5, low protection; observed network at 10,000 seeds):

| Network | links kept | median km | loss | SC share [90%] | worst 5% | across networks (5-95%) | degree beats exposure (mean / worst 10%) |
|---|---|---|---|---|---|---|---|
| Observed | 100% | 131 | 9.89 | 21% | 22% | - | yes / yes |
| Rewired | 76% | 138 | 9.76 | 21% [20, 21] | 22% | 18-23% | 83% / 88% |
| Rewired, coarse | 42% | 269 | 9.60 | 19% [19, 19] | 20% | 16-23% | 69% / 84% |
| 25% removed | 75% | 126 | 9.70 | 20% [20, 20] | 21% | 17-23% | 86% / 91% |
| 25% added | 100% (+25%) | 135 | 9.59 | 19% [19, 19] | 21% | 17-23% | 85% / 91% |

The supply-chain share and the adaptation ranking (degree < exposure < random in mean and ES1 on
every ensemble) are robust to the topology. The per-network spread includes Monte Carlo noise
(5 runs per network at 500 seeds; 100 at 10,000).

**Who is adapted** (`analysis.data.adapted_profile`, table `tableS_adapted_profile`; 100 assets,
SSP5-8.5, observed network, averaged over 50 seeds for the random and tie-broken degree rankings).
Protection costs are out of scope (authors' decision); the table describes the protected assets and
gives the loss avoided per USD of replacement value protected as a proxy if costs scale with value:

| Strategy | plants | mines | terminals | plant GW | value (bn USD) | degree | loss avoided (pp) | per USD protected |
|---|---|---|---|---|---|---|---|---|
| Random | 41 | 50 | 9 | 15.3 | 28.5 | 4.1 | 5.19 | 0.18 |
| Exposure | 30 | 60 | 10 | 9.5 | 18.6 | 3.9 | 5.84 | 0.32 |
| Degree | 55 | 41 | 4 | 19.8 | 35.4 | 6.5 | 6.39 | 0.18 |

Degree-based protection picks the large, connected plants; exposure-based picks deeply flooded
mines with lower replacement values. Per USD of capital protected, exposure-based protection avoids
the most loss: if protection costs scale with asset value the ranking at the mean can flip. To be
discussed in the manuscript.

**Provenance.** Adding `network.py` changes the code fingerprint, so `make status` reports all 109
earlier experiments as stale. Their results do not change (3 seeds each of the base case and the
degree-adaptation experiment rerun: bit-identical), but `make results`, the slides and `make archive`
refuse stale results: a full rerun (125 experiments x 10,000 seeds, about 12-13 h) is needed before
the next results build. Best done once, after the remaining code changes.

**Update (same day): fingerprint.** `scripts/run_experiments.py --verify-restamp N` accepts results
that are stale only because the code changed (same parameters and data): it reruns N stored seeds
(first to last) and restamps the manifest (with the earlier provenance and the check) only if every
rerun is bit-identical. All 125 experiments verified with 3 seeds each and restamped
(`results/logs/restamp_2026-11-08.log`).

## 25. Extreme asset-level losses: flood-depth extraction (2026-11-08, open)

The slides "Asset-level losses" and "Asset-level tail" show assets losing 60-73% of their value on
average over 10 years (up to 160% in the worst 1% of runs). These are direct losses (capital damage
about 40% of value, own downtime about 28%); the largest supply-chain loss of any asset is 24%.

* Only under SSP5-8.5: 44 assets above 50% (present climate: none; maximum 27.5%). They carry 55%
  of the SSP5-8.5 direct loss and 69% of its increase over the present climate.
* Depth statistic: the depth of an asset is the **maximum** over the ~450 GIRI pixels (90 m) within
  0.01 degrees (~1.1 km), as in Kerkhofs et al. (2025). At 5 of the 6 worst assets checked, the
  pixel at the asset is dry in every scenario and return period (Pegadapalli, Ukai, Nasik,
  Visakhapatnam port; Bhadradri in the present climate); the maximum comes from a river or harbour
  pixel. Wet portfolio assets have a median 5-year depth of 5 m; 16% of the portfolio has more than
  5 m at the 5-year flood.
* Climate signal: the SSP5-8.5 maps are not a smooth change of the present ones. 5-year depth
  SSP5-8.5 minus present: median +0.26 m, s.d. 2.8 m, range -9.7 to +8.2 m; at 13% of assets the
  SSP5-8.5 5-year depth exceeds the present 100-year depth (Bhadradri: 0 m present 100-year, 4.0 m
  SSP5-8.5 5-year at the asset pixel, 21.7 m at the 100-year). With protection = present 5-year
  depth, such jumps act as metres of unprotected water: 74% of the SSP5-8.5 direct loss is at
  assets whose SSP5-8.5 100-year depth exceeds their protection by more than 3 m.
* Decision needed: depth statistic at the asset, and how the climate signal enters. Any change
  re-extracts the depths (data change: full rerun).

**Decision (authors, 2026-11-08):** climate signal straight from the GIRI future maps (no change
factor); depth at an asset = **mean depth of the pixels within 1 km** (dry pixels count as 0):
power assets are large and floods around them also disrupt them. `scripts/extract_flood_depths.py`
now caches the full window per location (`data/external/giri_windows/`) and writes every statistic
to `flood_depth_statistics.parquet`; the model reads `flood_depth_statistic` (default `mean_1000`;
`legacy` reproduces the submitted depths exactly). Power plants (first 109 of 150, present 100-year
flood): wet 41% (legacy) vs 40% (mean 1 km); median depth if wet 4.19 m vs 0.19 m; maximum 28.5 m
vs 3.0 m; SSP5-8.5 100-year depth above protection: 40% of plants in both, mean excess 1.57 vs
0.56 m, more than 3 m: 16% vs 6%. Robustness: `*_depth_mean_500` and `*_depth_legacy` (with
counterfactuals). Changes the input data: full rerun needed.

## 26. Robustness of the conclusions, not of the losses (2026-11-08)

Authors: the robustness checks must test the key conclusions; losses are context. The five
conclusions of the manuscript (abstract and conclusion), each with one statistic, a 90% paired
bootstrap interval and a verdict (holds / inconclusive / fails; `analysis/conclusions.py`):

| | Conclusion | Statistic | Holds if |
|---|---|---|---|
| C1 | Supply chains are a material part of the loss | share = mean(linked - isolated) / mean(linked) | interval > 10% |
| C2 | Their share is larger in the tail | share in the worst 5% minus share | > 0 |
| C3 | Their share rises with protection | share at 100-year minus at 5-year protection | > 0 |
| C4 | Network-informed beats exposure-based protection | worst-1% loss, exposure minus degree (100 assets) | > 0 |
| C5 | Coal stocks are no substitute for targeted protection | worst-1% loss, 50 days of coal minus degree | > 0 |

Every robustness variant is run with twins on the same seeds (config `conclusion_checks`, expanded
by `prisk.provenance.load_config` into `<variant>__<twin>` experiments, 2,000 seeds each): `high`,
`high_isolated`, `degree_100`, `exposure_100`, `stock_50` (coal-stock variants have no stock twin;
network variants reuse their adaptation experiments). 359 experiments, about 1.77 million runs
(~18-19 h). Outputs: table `tableS_conclusions`, figures `conclusions_matrix` (SI) and
`conclusions_matrix_1/2` (slides), per-check `robustness_<key>` = the conclusions under that check
(the supply-chain share charts are now `robustness_share_<key>`), macros `\conc<C>Holds`,
`\concHolds<variant>`. Slides: the robustness section opens with the five conclusions and the matrix.

First reading on the old depths (legacy statistic, 10,000 seeds): SSP5-8.5 base case: all five
hold (C1 21%, C2 +1 pp, C3 +1 pp, C4 +2.5 pp, C5 +9.3 pp). Present climate: C1 and C2 hold, C3
**fails** (the supply-chain share falls from 22% to 14% with 100-year protection): the manuscript's
claim that supply chains gain weight as protection improves does not hold in today's climate.

**Depth extraction complete (2026-11-08):** 800 locations x 27 maps cached; the legacy statistic
reproduces the old `flood_depths.csv` byte for byte. Portfolio assets, present 100-year flood,
legacy -> mean within 1 km: wet mines 29% -> 27%, plants 42% -> 41%, terminals 71% -> 71%;
median depth if wet 8.27 -> 0.77 m (mines), 3.91 -> 0.18 m (plants), 5.62 -> 1.18 m (terminals);
SSP5-8.5 100-year depth more than 3 m above protection: 14% -> 7% (mines), 16% -> 5% (plants),
24% -> 0% (terminals). Tests pass with the new data (82).

## 27. Rerun with the 1 km mean depths: first stage (500 seeds, 2026-11-09)

Stage 1 of the staged rerun done (21:50-01:16, no failures; tables, figures, slides rebuilt).

* Asset-level losses: present climate none above 25% (maximum 23.5%, Paradip port); SSP5-8.5 11
  assets above 50% (was 44), 7 above 100% of value in the worst 1% of runs. They are where the
  SSP5-8.5 maps put 96-100% of the 1 km circle under 10-26 m at the 100-year flood (Godavari and
  Wardha valleys: Bhadradri, Manuguru, Ballarpur, Srirampur, New Majri, Junad, Niljai; ports of
  Krishnapatnam and Magadalla). Several are opencast mines already at 3-8 m today: possibly pits in
  the terrain model filled by the flood model.
* Headline (SSP5-8.5, low protection): mean loss 4.36% (was 9.89%), supply-chain share 25% (28% in
  the worst 5%).
* Conclusions (49 variants): C1 holds in 45, C2 in 38 (9 inconclusive), **C3 fails in 44** (the
  supply-chain share falls with protection: -7.7 pp in the base case), **C4 fails in 47**
  (exposure-based protection beats degree-based: worst-1% loss 0.68% vs 3.73% with 100 assets;
  mean 0.25% vs 1.93%), C5 holds in 47. C4 holds only with the legacy (maximum) depths: with the
  1 km mean, losses concentrate at a few deeply flooded sites, which the exposure ranking finds.

## 28. Plant coal stocks from observed data; rail closures re-examined (2026-11-09)

Rerun stopped by the authors (stage 2 at 641,004 of 718,000 runs) to fix further issues.

**Observed plant stocks** (`scripts/build_plant_stocks.py`, `scripts/calibrate_plant_stocks.py`,
`src/prisk/plant_stocks.py`; poppler added to environment.yml for pdftotext). CEA Fuel Management
Division, Daily Coal Stock Report (npp.gov.in; available from mid-2024): reports of the 1st and 15th,
July 2024 - October 2026, 55 reports, 9,274 station rows, 163-172 stations each (two layouts;
the newer one, from mid-September 2026, has a utility column and marks critical stations).

* Median days of stock (actual stock / requirement at the month's PLF): 21-25 days most months,
  16 in September and 12 in October (pithead 12 and 11); stations below 7 days 4-9% most of the
  year, 19% in September, 28% in October. Fleet stock fell to 9 and 7 days in mid-September and
  mid-October 2026 (44-60% of stations below 7 days). The model held about 26 days in September
  (constant CEA norm of 25 days at full load).
* Stations differ persistently: median log ratio to their group's monthly median, 5th-95th
  percentile 0.38-2.28 times.
* Model (base case, `plant_stocks: observed`): each plant orders up to a seasonal target, one for
  pithead plants (most links local in the rail-route table: 42 of 150) and one for the others,
  times a persistent offset drawn per run from the observed station offsets of its group. Targets
  calibrated (3 iterations x 40 runs, present climate, medium protection) so that the simulated
  monthly median matches the observed one: within 0.4% on average, 2.3% at most. Plants below 7
  days: 11% (September) and 15% (October) simulated vs 19% and 28% observed (temporary shortfalls
  of single years are not modelled). `inventory_days` now scales the observed targets (5 -> 0.2x,
  50 -> 2x); `plant_stocks: norm` is the former constant norm. Compiled engine only.
* New robustness variants: `ssp585_low_protection_stocks_norm`, `..._stocks_uniform` (no plant
  differences), both with conclusion twins.
* Effect (200 paired runs, SSP5-8.5, low protection): mean loss 4.45% -> 5.11%, supply-chain share
  26% -> 35%.

**Rail closures** (press and CEA reports): rain disrupts coal supply almost every monsoon (2018,
2019 Dipka, 2021, 2024, 2026), but the documented channels are mining, loading at sidings, rake
(train) shortages and longer wagon turnaround (one week -> about 15 days in 2022; government told
generators to buy their own rakes for the monsoon), unloading at plants, and congestion of rail
corridors (CEA directs rake diversion, e.g. to Koradi, August 2026). Line closures happen (Katihar
2017, 2-3 weeks, Rs 45 crore of repairs; Jamalpur-Bhagalpur 2024; Odisha-Andhra 2026 after cyclone
Arnab) but no report ties one to a plant shutdown. In the model rail closures cost 0.5% of the
supply-chain loss with the constant norm and 1.5% with observed stocks: a closed link only moves
orders to the plant's other suppliers and backups; closures need a 50-year flood (bridge design
flood) and last 10 days. Not modelled: closures at more frequent floods (formation, yards, sidings
are not built to the bridge standard), and network-wide loss of rail capacity in the monsoon (rake
shortage, turnaround). Decision pending.

## 29. Rail transit and monsoon congestion (2026-11-09)

Authors' choice (of the two options in section 28): network-wide loss of rail capacity in the
monsoon, modelled as time-varying lead times.

* **Transit** (`rail_speed_kmh`, default 23.8): until now coal arrived the day it was shipped. Rail
  links now take ceil(rail km / (23.8 km/h x 24 h)) days (average freight speed 2024-25, Standing
  Committee on Railways): 1-3 days (own links: 230 local, 437 one day, 209 two, 27 three). Local
  links (pithead) none; pairs without a route: straight line x 1.3.
* **Seasonal rail lag** (`rail_congestion`, with `rail_network`): from the CEA reports, coal received
  / coal burnt per calendar month for rail-fed and pithead stations (same mines, no mainline rail).
  Rail deficit d_m = 1 - ratio_rail / ratio_pithead, minus its annual mean (over the sample rail-fed
  stations ran stocks down relative to pithead ones: a trend), accumulated; lag = cumulative sum
  minus its minimum: about 0 in January, 1-2 days most of the year, 4.4 days at the end of
  September and October (`data/processed/plant_stocks/rail_lag.csv`). Rail links of a plant add
  the lag of the order day (fractions rounded at random). Noisy: about 4 report dates per month.
* Engine: `_lead` adds base transit + lag when an order is placed (own suppliers and backups);
  compiled engine only.
* Stock targets recalibrated with transit and lag (simulated within 0.8% of observed on average):
  rail-fed plants need order targets of 28-31 days to hold the observed 22-25 days on hand.
* Effect (200 paired runs, SSP5-8.5, low protection): loss 5.65%, supply-chain share 41% (worst 5%:
  44%). Rail effects 22% of the supply-chain loss (worst 5%: 17%), of which the monsoon lag 21% and
  flood closures 0.9%. Without the lag plants hold more coal in the monsoon (same ordering rules).
* Robustness: `ssp585_low_protection_no_rail_lag`, `..._no_transit` (both with conclusion twins);
  slide "Rail transit and monsoon congestion" (figure `rail_lag`). 383 experiments, 1.85 million
  runs in a full rerun.

## 30. Asset-level losses with the full new model: verification (2026-11-09)

300 runs each, present climate and SSP5-8.5, low protection (scratchpad asset_check.py; disruption
losses converted to lost days of output per year with the asset's contribution margin and the
discounted years of the horizon).

* Present climate: portfolio 3.09%; no asset above 25% of value (maximum 24.7%, Paradip); worst 1%
  of runs: one asset above 50%. SSP5-8.5: 5.61%; 13 assets above 50% (Bhadradri, Godavari-valley
  mines, Krishnapatnam and Magadalla ports), 12 above 100% in the worst 1% of runs.
* **Terminals lose 44-48 days of output a year to their own floods in the present climate**
  (Paradip, Dhamra, East Quay, Haldia, Hazira, Navlakhi, Bedi), mines in flooded valleys up to 41
  (present) and 90 days (SSP5-8.5). Cause: Hazus restoration times (COM4 480 days, IND4 540 days
  from the first centimetre above protection); terminals produce nothing until restored, and unlike
  plants (FEMA 1.22 m functionality threshold) terminals and mines have no threshold. The 1 km mean
  of port sites includes harbour and estuary water (Paradip: 82% of the circle wet at the 2-year
  flood). Documented: Paradip and Vizag cargo restarted within days after cyclone Montha (Oct
  2026); Thoothukudi back to normal within about a week (Dec 2023 floods); ports reopened after 8
  days (Biparjoy); Krishnapatnam 50 days after the 2015 floods (siltation, the extreme); Dipka mine
  about a month (2019). Hazus restoration times are for flooded buildings by occupancy class.
* **Losses without hazards**: with observed stocks, transit and the monsoon lag the model loses
  1.01% of portfolio value in the present climate without any flood or cyclone (no lag 0.50%, no
  transit 0.34%, constant norm and no transit 0.00%): plants run short in September-October in
  normal years. A third of the present-climate loss and a large part of the supply-chain share.
  Worst: Rajpura 10.4% of value. The supply-chain losses of 40-70 days a year at some plants
  (Sidhi, Rajpura, KSK Mahanadi, Meenakshi, Jojobera, SEPC Tuticorin) come from this baseline and
  from suppliers (mines, ports) down for 480-540 days.
* Decisions pending: downtime of terminals and mines; how to treat the no-hazard baseline.

## 31. Functionality threshold for terminals and mines; no-hazard losses kept (2026-11-09)

Authors: terminals and mines get the functionality threshold of the plants (FEMA 2013, 1.22 m above
protection; `terminal_functionality_threshold`, `mine_functionality_threshold`); above it the Hazus
restoration times still apply. Losses in years without floods or cyclones (monsoon shortages) are
kept: they are weather-related. Robustness: `ssp585_low_protection_no_threshold_terminals_mines`
(as before; with counterfactual and conclusion twins). Stock targets recalibrated (0.7%).

300 runs per scenario, low protection:

* Present climate: portfolio 1.55% (was 3.09%); maximum asset 15.4% of value (Manuguru mine), worst
  1% of runs 42.9%; terminals lose 1.5-6 days a year to their own hazards (was 44-48); mines at most
  21 days a year (Manuguru). Paradip keeps capital damage of 11.7% of value over 10 years.
* SSP5-8.5: 4.18% (was 5.61%); 13 assets above 50% of value, the sites the future maps put under
  10-26 m (Godavari-valley mines, Bhadradri, Krishnapatnam and Magadalla ports): above the threshold
  the Hazus restoration times (480-900 days) apply, 80-110 days a year, against a documented
  maximum of 50 days for a port (Krishnapatnam 2015).
* No-hazard losses: 1.03% of value (no lag: 0.51%), two thirds of the present-climate loss and
  about a quarter of the SSP5-8.5 loss; Rajpura 11.7% of its value (about 57 days of output a year).
  The asset values come from observed national load factors, which already include normal-year
  shortages.

## 32. Coastal floods (storm surge); losses of normal years as a component (2026-11-09)

Authors: ports are exposed to storm surge and coastal flooding, which the model lacked; map-based,
like the river floods.

* Data (`scripts/extract_coastal_depths.py`): WRI Aqueduct Floods v2 coastal inundation (Ward et al.
  2020; GTSR, Muis et al. 2016), 30 arcsec, depth in m, no protection, from
  aqueduct.wridata.org/AqueductFloods20/ (27 files, about 1.3 GB, data/external/aqueduct/). present =
  historical with subsidence; ssp585 = RCP8.5 2080 with subsidence, median sea-level rise (perc_50);
  ssp126 = RCP4.5 2080 (Aqueduct has no RCP2.6: a limitation). Return periods 2-1000; 200 years
  interpolated log-linearly between 100 and 250. Same depth statistics as the river maps (model:
  mean within 1 km). At 1 km resolution the circle holds only a few pixels and sea pixels are 0 (not
  NoData): depths at ports are coarse.
* Exposed portfolio assets (1000-year depth > 0): 11 terminals, 3 plants; 100-year depths 0.2-1.7 m.
* Model (`src/prisk/coastal.py`, `coastal_floods`, `coastal_segment_km` 200): coastal assets grouped
  into segments of at most 200 km (complete linkage, per sea); Poisson events per return-period bin
  and segment; day of the year from the monthly cyclone genesis of the sea in the IBTrACS event set
  (Bay of Bengal peaks October-November and May; Arabian Sea May-June and October-November); impact
  through the river-flood curves above the coastal protection (present depth at the protection return
  period) and the functionality threshold; adaptation protects against both; adaptation eligibility
  and the exposure ranking use the larger of river and coastal 1000-year depth. Not modelled: surge
  timed with the simulated cyclones (the cyclone wind and port closures stay separate events), rail
  closures by coastal floods.
* Stock targets recalibrated (0.7%). 300 runs: present climate portfolio 1.57% (ports 7-15% of value
  over 10 years, mostly capital damage; own downtime 0.3-6 days a year); SSP5-8.5 4.37% (Paradip about
  a third of its value, Hazira 45%; port downtime 9-23 days a year, Krishnapatnam and Magadalla about
  95).
* **Normal years** (`hazards: false`, experiment `nohazard`): no floods, cyclones or coastal floods.
  Kept in the losses (authors: weather-related), reported as "of which normal years" in the
  decomposition (`mean_normal`, `tail_normal`; macros decNormal...).
* Robustness: `ssp585_low_protection_no_coastal` (+ isolated, conclusion twins),
  `..._coastal_segment_100`; slides "Coastal floods" (methods) and the coastal robustness slide.

## 33. Interim results of the staged rerun (500 seeds, 2026-11-09)

Full model (mean-1 km depths, observed plant stocks, rail transit and monsoon lag, 1.22 m threshold for
all assets, coastal floods). 399 experiments, no failures. Conclusion verdicts over 56 variants:
C1 holds 56/56; C2 holds 11, inconclusive 43, fails 2; C3 holds 49, fails 4; **C4 fails 53/55** (holds only
with the submitted max-in-buffer depths); C5 holds 48/53.

- C4: protecting the 100 most exposed assets brings the SSP5-8.5 mean loss to 1.23% (floor with every
  exposed asset protected: 1.11%); the 100 highest-degree assets only to 2.25%. With the finer depths,
  exposure ranking finds the assets that actually flood; degree ranking does not.
- Normal years (no hazards) cost 0.97% a year, all through the supply chain (isolated assets lose nothing
  without hazards). They inflate C1 and C3: net of the paired no-hazard run, the supply-chain share is
  21.5% (present) and 17.3% (SSP5-8.5) instead of 70.6% and 36.0%; under SSP5-8.5 the net share *falls*
  with high protection (17.3% -> 15.3%), so C3 holds there only through the constant normal-year loss.
- Asset level, present climate (300 runs): no asset above 25% of value (max 17%, Paradip terminals, mostly
  storm-surge capital damage). SSP5-8.5: the known map-driven hotspots (Godavari valley mines, Bhadradri,
  Krishnapatnam, Magadalla) at 50-70% of value, 80-110 days of downtime a year.

## 34. C4 alternatives: combined and simulated-loss rankings (2026-11-09; scratch test, not yet in src/)

Tested on the base case (low protection), 500 paired seeds, 25/50/100 assets protected; driver and rankings
in the session scratchpad (c4/). Option 2: 1000-year depth x degree. Option 3: rank by (a) expected own loss
in the isolated network, (b) the reduction of the portfolio loss when the asset alone is protected (ablation
of all 188 / 160 flood-exposed assets on 50 training seeds not among the evaluation seeds).

Mean / worst-1% loss (% of value), SSP5-8.5 (no protection 4.30 / 7.53):

| ranking          | 25          | 50          | 100         |
|------------------|-------------|-------------|-------------|
| degree           | 3.21 / 5.58 | 2.87 / 5.30 | 2.25 / 4.40 |
| depth (exposure) | 3.24 / 6.29 | 1.91 / 4.09 | 1.23 / 3.14 |
| depth x degree   | 2.62 / 4.92 | 2.10 / 4.28 | 1.27 / 3.16 |
| own loss         | 1.91 / 3.84 | 1.34 / 3.21 | 1.13 / 3.03 |
| systemic loss    | 1.92 / 3.91 | 1.34 / 3.19 | 1.15 / 3.08 |

Present climate (no protection 1.55 / 3.53): the same order; own and systemic loss best at every budget
(25: 1.26 / 3.10 vs depth 1.41 / 3.34), degree worst.

- Depth x degree beats depth only with 25 assets (SSP5-8.5); worse at 50 and 100.
- Simulated-loss rankings beat depth and degree at every budget, mean and tail (paired 90% intervals exclude 0,
  except the SSP5-8.5 tail at 100 assets).
- Systemic vs own loss: no gain (inconclusive or slightly worse). Spillovers are 13% (SSP5-8.5) / 16% (present)
  of the summed single-asset gains, but the rankings overlap 22/25, 43-47/50, 85-88/100 (Spearman 0.85-0.86).
- Conclusion: network position does not identify the assets to protect; expected loss does. C4 as stated
  ("network-informed beats exposure-based") is not supported by any of the variants.

## 35. Base case: submitted depth statistic; thresholds 1.22 m (plants) and 0.3 m (terminals, mines) (2026-11-09)

Authors' decisions:

* Depth at the asset back to the submitted statistic (`flood_depth_statistic: legacy`, maximum of the GIRI
  pixels within 0.01 degrees): it was provided by the climate scientist and is not changed unilaterally. The
  mean within 1 km (both climates) and the asset's own pixel become robustness variants
  (`*_depth_mean_1000`, `*_depth_pixel`, with counterfactuals and conclusion twins). Coastal depths use the
  same statistic.
* Functionality thresholds above protection: power plants 1.22 m (FEMA 2013 power-plant curve: switchgear
  0.91 m above grade, fully submerged and failed at 1.22 m); terminals and mines 0.3 m (Pregnolato et al. 2017,
  "The impact of flooding on road transport: A depth-disruption function", Transportation Research Part D
  55, 67-81, p. 76: "a road is assumed to be impassable only when the limit of 30 cm is reached"; 300 mm is
  where passenger vehicles start to float, Table 2). Above the thresholds, the Hazus restoration times.
  Robustness: terminals and mines at any depth (0 m) and from 1.22 m as plants.
* Protection: excess over the protection depth (as submitted), described as protection by site elevation
  to the design-flood level (Hazus first-floor convention). Full depth above the protection return period
  (FLOPROS style) tested: present-climate ports lose 47% of their value to capital damage over 10 years
  (implausible); kept as a possible robustness check. CEA Construction Regulations 2010, Part B, Reg. 13(2):
  formation level of coal/lignite stations at least 1.0 m above the site's high flood level (checked).

Check (150 seeds, low protection): present 3.55% (worst 1% 5.95%), hazard part 2.53%, supply-chain share of
the hazard loss 20%; SSP5-8.5 12.75% (worst 1% 18.5%), hazard 11.73%, share 29%. Asset level: present max
30.8% (Gandhinagar), terminals 17 days a year of own downtime (median; max 58); SSP5-8.5 55 assets above 50%,
terminals a median 115 days a year: Hazus restoration times (480+ days) from 0.3 m. Open: short outages for
0.3-1.22 m at terminals and mines (access disruption), plant stock recalibration, rerun.

## 36. Outliers: access outage and no new damage during repair; full rerun (2026-11-09)

Authors' decision: both in the base case.

* A, no new capital damage during restoration (`damage_during_repair: false`; `Asset.repair_adjusted`): a flood
  or cyclone that hits an asset still down after an earlier event adds damage only beyond the damage under
  repair (before, every event booked its full damage, so assets were paid for several times while being
  rebuilt). Applies to the object-oriented and the compiled engine.
* B, access outage at terminals and mines (`access_outage_*`, `flood_curves`): from the 0.3 m threshold up to
  1.22 m above protection, downtime rises linearly from 7 days to the documented maximum (terminals 50 days,
  Krishnapatnam 2015; mines 30 days, Dipka 2019) instead of the Hazus restoration times (480+ days); from
  1.22 m the Hazus times. Thresholds unchanged. Robustness: `ssp585_low_protection_access_hazus`.

Test (150 seeds, 5-year protection; base of section 35 -> A + B): present 3.55% -> 2.72% (hazard 2.53 -> 1.70);
SSP5-8.5 12.75% -> 10.15% (worst 1% 18.5 -> 14.8). Terminals' own downtime, present: median 17 -> 4 days a year
(max 58 -> 24); SSP5-8.5: 115 -> 20 (max 153 -> 110); assets above 50% of value under SSP5-8.5: 55 -> 38.
Remaining: capital damage at ports under SSP5-8.5 (about 40-50% of value over 10 years; candidate: rebuild above
the flood level) and Hazus times above 1.22 m (a 180-day cap brings the worst asset to 61%; needs a source).

Plant stock targets recalibrated on the new base (mean error 0.7%, max 2.0%). flood_depths.csv regenerated with
the legacy statistic (identical to the statistics parquet). All results deleted (authors: delete, do not
archive; about 97 GB incl. results/stale). Full rerun in stages (500, 2,000, full; 413 experiments, 1.99M runs).

## 37. Mine output dip in August-September: pithead target includes the plants' stock change (2026-11-10)

Found on the calibration slide (coal through the year): weekly mine output fell to about half the annual mean
from mid-August to mid-September (September 0.62 against 0.81 in the Ministry of Coal data) and overshot to
1.26-1.30 in October-November. Not a hazard effect (same in a run without hazards). Cause: the plants' seasonal
stock targets (section 28) fall in August-September and rise in October-November; plants reach a lower target
by ordering less, and mines, which produce to their orders, cut output. With the constant CEA norm the dip is
gone. The pithead target (section 21) was built from production minus consumption only, i.e. it assumed
dispatch follows consumption.

Authors' decision: the pithead target also takes the plants' planned stock change into account
(`pithead_target_plant_stocks: true`; `experiment.plant_stock_change`, `seasonality.pithead_target_profile`):
dispatch = domestic demand d(t) + the daily change of the plants' stock targets (burn-weighted over the plants
of the run, with their offsets and scaling; sums to zero over the year). Mines put the coal plants do not
order into pithead stock instead of cutting output. Under hazards mines still produce to their orders.
Side effect: the pithead target is 45 days in September-October (before 37 and 35); its minimum moves to
November; range 35-53 days.

Plant stock targets recalibrated (mean error 0.9%, max 2.0%). Calibration (100 runs): mine output relative to
the annual mean, August 0.78 (data 0.80), September 0.78 (0.79), October 0.96 (0.91); weekly median at least
0.75 (before 0.47). Plant burn and stocks still match. Test: test_pithead_target_absorbs_plant_stock_change.
The full rerun of section 36 was stopped at 314,000 of 1.99M runs (stages 500 and 2,000 complete); its results
are on the previous base.

## 38. Stock scaling applies to the on-site part of the plants' targets (2026-11-10)

Found on the rail-closure slide (what a closure does to a plant): with 5 days of coal the example plant's daily
output swung between about 40% and 100% and lost 41.5 days of output in days 110-300 even without any
closure. Cause: plants order up to a target that counts coal on order and in transit (order-up-to on the
inventory position), and `inventory_days / 25` scaled the whole target. Coal in transit (rail days plus the
seasonal rail lag, about 5 days for this plant) does not shrink with the stock a plant holds, so at a fifth
of the target the plant kept 0.1-0.6 days on site and lived hand to mouth. The base case was unaffected (its
targets are calibrated to the observed on-site stocks).

Authors' decision: the scale applies to the on-site part only (`experiment.scale_plant_stocks`,
`experiment.coal_in_transit`): target = (calibrated target - coal in transit) x scale + coal in transit, coal
in transit = recipe-weighted transit days of the plant's links plus the rail lag on rail links. No change at
the base scale (checked: a calibration run is bit-identical). The mines' pithead targets (section 37) are now
set after this step. Example plant, 5 days of coal: lost output without closure 2.3 days (before 41.5),
10-day closure 3.7 (47.4), 30-day 9.1 (57.5), 30-day without rerouting 33.6 (58.5). test_observed_plant_stocks
updated.

Open (found while checking): at 5 days the fleet still runs nearly empty in a year without hazards (median
on-site 0.3 days in January, fleet output 0.82 of normal). Without backup suppliers 3.3 days and 0.96. The
switch to backups (on-site stock below half the target for 14 days) adds 3 days of transport plus the backup's
transit to every split order, and backups have no spare output in the full-market network. Base case, no
hazards, one seed: fleet output 0.974 with backups, 0.985 without.

## 39. Backup switch: low stock measured on site (2026-11-10)

Authors' decision (option 1 of the open point in section 38): plants switch to backup suppliers when their
on-site stock is below `switch_threshold` (0.5) times the on-site part of their target (target minus
expected coal in transit, `experiment.coal_in_transit`), not the whole target (which counts coal on order and
in transit). `switch_on_site: true` (Parameters; False = before); compiled engine argument TRANSIT_T
(`Asset.transit_profile`). Plants with the constant CEA norm (`plant_stocks: norm`) keep the old test.

Check, no hazards, one seed, fleet output (share of normal): base 0.974 -> 0.982 (without backups 0.985);
5 days of stock 0.82 -> 0.866 (on-site stock in January 0.3 -> 3.0 days; without backups 0.956); 50 days 0.984
(0.985). Remaining at low stocks (authors: stop here; to be stated in the robustness discussion): backup orders
add 3 days of transport plus the backup's transit, and backups have no spare output in the full-market
network, so they take coal from their own clients; at 5 days this costs about 9% of normal-year output.

Plant stock targets recalibrated (mean error 0.6%, max 2.4%). Calibration (100 runs): mine output August 0.79
(data 0.80), September 0.78 (0.79), October 0.96 (0.91); plant burn and fleet stocks match as before. 90 tests
pass.

## 40. What the normal-year loss is made of (2026-11-10, current code, 100 seeds, no hazards)

Authors' view: the loss in years without floods and cyclones is a weather-related supply-chain impact (the
monsoon). Test (portfolio loss, % of value; all of it is supply-chain loss, isolated runs lose nothing):
base 0.55; without the monsoon dispatch cap 0.36; also without the monsoon mine output cap 0.38 (no further
change); also without the seasonal rail lag 0.17; also without the other seasons (consumption profile,
pithead stocks, seasonal plant stock targets) 0.00. With every season removed but backups and demand noise
kept: 0.00. Demand noise alone: no effect (0.56). Without backups (seasons kept): 0.24.
Reading: all of the normal-year loss comes from the seasonal (monsoon) constraints; none from model noise.
Backups do not create loss on their own but more than double the seasonal loss (0.24 -> 0.55): plants that
switch in the monsoon take coal from other plants and add transit (section 39).

## 41. Trained protection rankings: own loss and systemic loss; conclusions C6 and C7 (2026-11-10)

Authors' decision: add the protection strategies of the C4 alternatives (section 34) to the final run, so
that the reframing of C4 can be chosen with all cases tested.

* Strategies (`apply_adaptation`): `own_loss` (each flood-exposed asset's expected own loss, USD, in the
  network without links: an asset-by-asset risk assessment) and `systemic_loss` (portfolio loss avoided,
  percentage points of value, spillovers included, when only that asset is protected: ablation), read from
  data/processed/protection_rankings/<climate>_<strategy>.csv; `asset:<id>` protects one asset (training).
  The ranking file is part of the fingerprint of the experiments that use it.
* Training (`scripts/train_protection_rankings.py`, `make rankings`): base model (low protection, observed
  stocks), SSP5-8.5 and present climate, 100 training seeds from their own stream (none of them an evaluation
  seed): base, isolated and one run per eligible asset and seed. Rankings trained on the base are used in every
  variant (a planner ranks with the base model; the variant asks whether the choice still pays off).
* Experiments: own_loss and systemic_loss for 50-250 assets (SSP5-8.5, low protection, as the other
  strategies), on the four alternative networks (100 assets), and as conclusion twins own_loss_100 and
  systemic_loss_100 in every variant that tests C4. 535 experiments, 2.37M runs (+388,000).
* Conclusions (`analysis.conclusions`): C6 own-loss ranking beats exposure-based protection (worst 1%,
  exposure minus own loss > 0); C7 spillovers improve the choice (own loss minus systemic > 0; holds =
  spillovers change which assets to protect, fails/inconclusive = they do not). C6 supports the reframing
  C4' ("protect by expected loss"), C7 failing or inconclusive supports C4'' ("spillovers do not change which
  assets to protect"). Tables, figures and macros include the two strategies (labels, colours, macros
  OwnLoss and Systemic). Test: test_ranked_protection_strategies.

## 42. Case studies Hudhud 2014 and Fani 2019; slides on C6 and C7 (2026-11-12)

Authors' request: redo the Hudhud and Fani case studies with the revised model (the submitted comparisons came
from deleted notebooks and an older model), three slides each (map and reported damage; how the model measures
the impact; computed against reported), and explain C6 and C7 in the deck.

* `analysis/case_studies.py` (`make case-studies`): the IBTrACS track (Hudhud 2014279N11096, Fani
  2019116N02090) through the model's ER11 wind field; one event on the landfall day in the present-climate base
  case (low protection, observed stocks, hazards off otherwise): damage (Emanuel), downtime (curve; ports at
  least 4 days from 17.5 m/s), rail closures (3 days, basins the track enters). No rain floods or surge.
  200 seeds, each paired with a run without the storm. The storm shifts the shared random stream (transport
  times, demand noise), so assets far from the storm differ by chance: per-asset means with standard errors,
  totals with 90% intervals of the mean.
* Hudhud (USD m, 2023-24 prices): capital 127.6 (Vizag Thermal 53.3, Simhadri 51.6, Visakhapatnam coal terminal
  22.6), lost output at the assets hit 6.0, supply chain 8.4 (90%: 7.6-9.3). Against reported (Lok Sabha USQ
  3148, 11 Dec 2014; PTI 30 Oct 2014): Simhadri downtime 8 days (restart 4, full output about 18); lost
  generation 68 GWh for the model's 500 MW (271 GWh scaled to the station's 2,000 MW) against 373; capital
  damage USD 51.6 m against repairs of INR 34 crore (USD 5.6 m): 9 times too high (37 per MW). Port: USD 23 m
  (coal terminal) against INR 232 crore (USD 38 m, whole port); closure 9 days against 5-7.
* Fani: 12 supply-chain assets above 17.5 m/s, 5 above 25.7; capital 2.3, lost output 1.0, supply chain 0.6
  (90%: -0.9 to 2.1). Cyclone Fani DLNA (Govt. of Odisha, World Bank, ADB, UN 2019): power-sector damage
  INR 8,139 crore (USD 1,163 m) is all transmission and distribution (Table 6.3), revenue loss INR 253.5 crore;
  no damage to generation reported. Paradip handled 3.5 lakh t on 5 May (2 days; model 4).
* Findings for the authors: (1) the Emanuel (2011) curve overstates wind damage to power plants by about an
  order of magnitude at 50 m/s; (2) Simhadri is 500 MW in the network (one GEM row), the station 2,000 MW;
  (3) Vizag Thermal (HNPCL, 1,040 MW) is in the network but first supplied the grid in January 2016; (4) the
  submitted comparisons do not hold: Fani's USD 1.16 bn is grid damage outside the model, and the Vizag Steel
  Plant figures are for the whole steel works.
* Slides: six case-study frames after the cyclone backtest (calibration section); figures case_map_*,
  case_mechanics_*, case_losses_*; tables case_hudhud.tex, case_fani.tex, macros case_studies.tex. Two frames on
  C6 and C7 after Targeted adaptation (figure ranking_scatter); the adaptation table and the robustness list
  include both rankings; the conclusion matrices have a key with the full statement of every conclusion.

## 43. Robustness: cyclone damage calibrated to Hudhud at Simhadri (2026-11-12)

Authors' request after section 42. `Parameters.tc_damage_scale` (default 1: Emanuel as published) multiplies the
cyclone damage fraction (`Asset.tc_impact_parameters`); downtime unchanged. Variant
`ssp585_low_protection_tc_damage_simhadri` (x 0.03: repairs INR 34 crore in 2014, about 48 crore in 2021-22 prices
(CPI x 1.42), 0.29% of a 2,000 MW station at INR 8.34 crore/MW, against 10.3% from the curve at 49.5 m/s), with
counterfactual and all conclusion twins (10,000 / 2,000 seeds, 34,000 runs, no failures). The code change was
verified neutral: all 535 experiments reproduced bit for bit on 3 seeds each and were restamped.

Result (SSP5-8.5, low protection, 10,000 runs): mean loss 9.80% (base 9.99%); capital damage 3.83 (base 4.02);
supply-chain loss 2.82 (unchanged); supply-chain share 28.7% (28.2%). Conclusions as the base: C1-C6 hold, C7
fails (C4 1.70, C6 5.70, C7 -0.04). Reading: cyclone wind damage is a small part of the loss (about 0.2 of the
4.0 points of capital damage); the overstatement found at Simhadri does not change the results.

## 44. Plant capacities are one unit per station (2026-11-20, open; parked by the authors)

Found while measuring coverage. Each power station appears once in the compiled data (285 plants, 74.5 GW; 150 in
the network, 59.1 GW) with the capacity of one unit instead of the station total: the largest value is 800 MW
(Vindhyachal 210 MW, Sasan 660, Tata Mundra 800, Talcher Kaniha 500, Rihand 500, Sipat 660, Korba STPS 200, Singrauli
200; Simhadri 500 of 2,000, see s42). Likely cause: deduplication of GEM unit rows kept the first unit instead of
summing the units. The submitted "more than 80% of capacity" equals the network's share of the compiled plant
capacity (79%), not of India's (~210 GW).

Effects if fixed (station capacity = sum of operating GEM units per location): plant revenue, value and replacement
value, plant coal need (239 Mt/yr now; would approach the 816 Mt/yr the network's mines and terminals supply and the
777 Mt burnt nationally), the split of mine output over clients, coverage; requires plant stock recalibration and a
full rerun. Needs the raw GEM trackers (Global Coal Plant / Coal Mine / Coal Terminals Tracker) in data/raw/gem/
(download form; authors). Authors: leave for now.
