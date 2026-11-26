# PRISK: supply-chain propagation of physical climate risk

Replication package. Authors: Ruben Kerkhofs (KU Leuven) and Mark Bernhofen (University of Oxford).

PRISK is an agent-based, daily-time-step simulation of a supply-chain network
of Indian coal mines, coal terminals and coal-fired power plants. Floods and
tropical cyclones damage assets and interrupt production; the resulting
shortages propagate through the network and are translated into asset-, firm-
and portfolio-level value losses.

This README follows the [Social Science Data Editors template README](https://social-science-data-editors.github.io/template_README/).

---

## 1. Quick start

```bash
# 1. Environment (conda-forge; see section 4)
conda env create -f environment.yml
conda activate prisk
pip install --no-deps -e .

# 2. Inputs that are not versioned in git (see section 2)
make data            # downloads, verifies checksums, rebuilds the cyclone tracks

# 3. Check the installation (a few seconds)
make test

# 4. Full replication
make simulate JOBS=8   # Monte Carlo experiments (config/experiments.yaml)
```

The scripts that turn the simulation results into the paper's tables and
figures are being rebuilt for the revision (see `REVISION_NOTES.md`).

Or, with Docker: `docker build -t prisk . && docker run --rm -v "$PWD/results:/prisk/results" prisk make all`.

Run `make help` for every available step.

---

## 2. Data availability and provenance

All data used in the paper are publicly available.
- Files that may be redistributed are versioned in `data/raw/` (source data)
  and `data/processed/` (data constructed by the authors).
- Large files are downloaded by `scripts/download_data.py` into
  `data/external/` and verified against SHA-256 checksums.
- The cyclone event set is built from IBTrACS by `scripts/build_tc_event_set.py`.
  Its catalogue, annual rates and manifest are versioned; the full tracks are
  rebuilt deterministically from the IBTrACS release recorded in the manifest.

| Data set | File(s) | Source | Licence | How obtained |
|---|---|---|---|---|
| Supply-chain network: coal mines, terminals and power plants (location, capacity, replacement value), firms, ownership and supplier–client links | `data/processed/supply_chains/supply-chain-present.xlsx` (sheets `assets`, `firms`, `ownership`, `supply chain`; the `flood exposure` sheet is superseded by the row below) | Constructed by the authors from the Global Energy Monitor trackers (Global Coal Plant Tracker, Global Coal Mine Tracker, Global Coal Terminals Tracker; CC BY 4.0) and the coal linkage data described in the paper | MIT | in repository |
| River-flood depth at every asset, return periods 2–1000 years, for the current climate, SSP1-2.6 and SSP5-8.5 (2051–2100) | `data/processed/flood_depths/flood_depths.csv` and `manifest.json` | GIRI river flood hazard maps, 3 arcsec (CDRI / UNEP-GRID; Alfieri et al.); maximum depth within 0.01° of the asset, as in Kerkhofs et al. (2025). Extracted by `scripts/extract_flood_depths.py` from the GIRI GeoServer (WCS) | CC BY 3.0 IGO | in repository (`make flood-depths` re-extracts) |
| Depth–damage and depth–downtime curves | `data/raw/damage_curves.xlsx` | Huizinga et al. (2017) JRC global depth–damage functions; the model uses the `damage` (fraction of replacement value) and `production` (days of downtime) columns | see source | in repository |
| River basins, level 6, Asia | `data/raw/hydrobasins/hybas_as_lev06_v1c.*` | HydroBASINS v1c, Lehner & Grill (2013) | HydroSHEDS licence (free use with attribution) | in repository |
| Basin outlets, India | `data/raw/hydrobasins/HA_L6_outlets_India_constrained.csv` | Constructed by the authors from HydroBASINS | MIT | in repository |
| Daily river discharge per basin, 1979–2015 | `data/external/india_basins_timeseries.csv` (49 MB) | GloFAS-ERA5 river discharge reanalysis, Copernicus Emergency Management Service (Harrigan et al. 2020) | Copernicus licence (free use with attribution) | `make data` |
| Tropical-cyclone event set: 455 North Indian Ocean storms of the seasons 1980–2025 with 10 synthetic variants each, and annual storm rates per category | `data/processed/tc_event_set/` (catalogue, annual rates, manifest) | Built by `scripts/build_tc_event_set.py` from IBTrACS v04r01, issued 2026-10-30 (Knapp et al. 2010), with CLIMADA 6.1.0 (Aznar-Siguan & Bresch 2019) | IBTrACS: public domain; CLIMADA: GPL-3 | in repository |
| Full tracks of the event set | `data/external/tc_tracks/<sid>.pkl` (≈ 190 MB) | Rebuilt from IBTrACS with CLIMADA | as above | `make data` |
| Cyclone frequency change per climate scenario | computed at run time (`prisk.tropical_cyclone.tc.knutson_rate_multipliers`) | Knutson et al. (2020), converted to the 1980–2025 baseline by Jewson (2021), as implemented in CLIMADA; frequency-only scaling; SSP1-2.6 and SSP5-8.5 use the 2.6 and 8.5 forcing levels | — | — |
| Cyclone–flood coupling (flood-rate multiplier per basin) | `data/processed/alpha_params_tc.xlsx` | Estimated by `scripts/calibrate_tc_flood.py` on 1980–2015 | MIT | in repository |

---

## 3. Repository structure

```
├── config/experiments.yaml      every experiment and its parameters
├── data/
│   ├── raw/                     source data, unchanged (versioned)
│   ├── processed/               data constructed by the authors (versioned)
│   └── external/                downloaded / rebuilt inputs (git-ignored, `make data`)
├── scripts/
│   ├── download_data.py         fetch and verify data/external
│   ├── extract_flood_depths.py  GIRI flood depths at the assets, per climate scenario
│   ├── build_tc_event_set.py    cyclone event set from IBTrACS with CLIMADA
│   ├── calibrate_tc_flood.py    cyclone–flood coupling per river basin
│   ├── run_experiments.py       run every experiment × seed in parallel (prisk.experiment)
│   └── build_archive.py         replication archive for Zenodo
├── src/prisk/                   the simulation model (Python package)
│   ├── experiment.py            one Monte Carlo run: network, hazards, dynamics, results
│   ├── engine.py                compiled (numba) engine for the daily supply-chain dynamics
│   ├── provenance.py            fingerprints of results (code, data, parameters)
│   └── paths.py                 single place where all file locations are defined
├── analysis/                    tables and figures from the results (`make results`)
│   ├── data.py                  results loading (provenance-checked), portfolio loss, statistics
│   ├── tables.py                Tables 1-4 and the sensitivity table (CSV + LaTeX)
│   ├── figures.py               all figures (PDF)
│   └── style.py                 house style of the figures
├── paper/                       manuscript (`make paper`); paper/submitted/ = submitted version
├── slides/                      slide deck (`make slides`; beamer theme of the QuantMinds deck)
├── tests/                       fast tests (`make test`)
├── results/                     all generated output (git-ignored)
├── environment.yml, Dockerfile, requirements.txt, pyproject.toml
└── Makefile                     replication pipeline
```

The model code (`src/prisk`) is organised in sub-modules:

| Module | Contents |
|---|---|
| `asset` | producing assets, with their production, inventory and ordering logic |
| `firm` | ownership and firm-level aggregation |
| `relationships` | supplier–client links |
| `kernel` | the discrete-event scheduler; `Kernel.run(engine=...)` selects the engine |
| `engine` | compiled engine for the daily dynamics, identical to the object model (see below) |
| `experiment` | one complete Monte Carlo run for the Indian coal-power network |
| `flood`, `tropical_cyclone`, `utils` | hazard simulation (`utils`: flood curves and the basin flood model; `tropical_cyclone`: cyclone simulator and the Knutson scaling) |
| `shock` | production shocks and recovery |
| `demand` | demand and demand forecasting |
| `insurance` | insurers and premiums |

---

## 4. Computational requirements

### Software

- Python 3.12.8 and the packages pinned in `environment.yml` (conda-forge).
  CLIMADA 6.1.0 needs GDAL, PROJ and GEOS, so conda-forge is the recommended way to install.
- `requirements.txt` lists the same packages for pip-only installs.
- `Dockerfile` builds the complete environment from `environment.yml`.
- The results of the original submission were produced on Code Ocean (Linux, conda, Python 3.12.8).

### Randomness

- Every Monte Carlo run uses one seed from `data/processed/random_seeds.csv`.
  The seed is passed to `numpy.random.seed` before the network is built and
  again before the hazards are simulated, and seeds the random numbers of the
  supply-chain dynamics.
- `scripts/run_experiments.py` creates the seed list deterministically from
  `master_seed` in `config/experiments.yaml` the first time it runs. Every
  later run reuses the same list.
- A given seed reproduces the same run bit for bit (`tests/test_reproducibility.py`).
- The synthetic cyclone tracks use the seed recorded in
  `data/processed/tc_event_set/manifest.json`. `make data` rebuilds them from
  the IBTrACS release recorded there and checks every track against the
  versioned catalogue.

### Model engines

The daily supply-chain dynamics are implemented twice:

- the object model in `src/prisk/asset`, `firm` and `kernel` — the readable
  reference implementation (`Kernel.run(engine="reference")`);
- a compiled engine in `src/prisk/engine.py` (numba), used by default.

In a deterministic configuration (fixed lead times, next-day transport, no
demand noise) both give bit-for-bit identical results: on random test networks
(`tests/test_engine.py`) and, verified during the revision, on the full Indian
network over 10 years. With random lead
times, transport times and demand noise they draw from the same distributions,
from different random-number streams; their averages agree.

### Hardware and run time

Measured on an Apple silicon Mac (macOS 15.7, 28 cores):

| Step | Time |
|---|---|
| One 10-year Monte Carlo run (847 assets), per core | ≈ 1 s (≈ 4 s start-up per worker process) |
| 300 runs on 20 worker processes | 22 s (13 runs/s) |
| 420 runs on 28 worker processes | 28 s (15 runs/s) |
| All experiments in `config/experiments.yaml`, 500 seeds each | ≈ 4–5 min on 28 cores |
| Wind fields of all cyclone tracks at the assets (once, cached in `data/external/tc_tracks/`) | ≈ 25 s |
| Cyclone event set (`make event-set`) | a few minutes |

For comparison, one run of the original code took ≈ 90 s.

- Monte Carlo runs are independent of each other. `make simulate JOBS=<n>`
  runs *n* of them in parallel, and an interrupted job restarts where it stopped.
- Memory: ≈ 0.7 GB per worker process after start-up, at most ≈ 1.3–1.7 GB
  in long jobs. By default the runner uses one worker per core, but at most
  one per 2 GB of memory.
- `scripts/build_tc_event_set.py` downloads IBTrACS (≈ 25 MB) on its first
  run and writes ≈ 190 MB of track files.

---

## 5. Instructions for replicators

1. Create the environment (section 1) and run `make data`.
   - Every downloaded file must be reported as `[ok]`.
   - The event-set check must report that all tracks match the catalogue.
2. Optional: `make flood-depths` re-extracts the GIRI flood depths,
   `make event-set` rebuilds the cyclone event set from the latest IBTrACS
   release, and `make calibrate` re-estimates the cyclone–flood coupling. The
   committed versions in `data/processed/` are the ones used in the paper.
3. `make simulate JOBS=<cores>` runs every experiment in `config/experiments.yaml`.
   - Output: `results/{asset,firm}_results/<experiment>/<seed>.parquet`.
   - Finished runs are skipped when the job is restarted.
   - Failed runs are listed in `results/logs/failures.csv`.
   - Model constants (inventory days, minimum load, capacity headroom, ...)
     are set in the `model` block of `config/experiments.yaml`.
4. `make paper` builds the manuscript (`paper/main.pdf`, tectonic);
   `make paper-diff` the tracked-changes version against `paper/submitted/`.

### Stale results

Every experiment folder holds a `manifest.json` with a fingerprint of the
parameters, the model code (`src/prisk`) and every input file, together with
the git commit and package versions. `make status` lists each experiment as
`current`, `stale` or `empty`. The runner only reuses seed files of an
experiment whose fingerprint is unchanged; if code, data or parameters changed
it stops, and `scripts/run_experiments.py --replace-stale` moves the old results
to `results/stale/` and recomputes them. Analysis code can call
`prisk.provenance.check("<experiment>")`, which raises for stale results.

### Archive

`make archive` writes the input data (including the IBTrACS release of the
event set) and all results, with SHA-256 checksums, to `dist/zenodo/`; it
refuses to run while any experiment is stale or incomplete. The code is
archived through a GitHub release (metadata in `.zenodo.json`).

---

## 6. Tables, figures and the code that produces them

`make results` (`python -m analysis.tables` and `python -m analysis.figures`)
produces every table and figure from the results in `results/`. Results whose
provenance fingerprint does not match the current code, data and parameters
are refused; experiments without results are skipped and listed.

Portfolio loss (as in the submission): the exposure-weighted asset impact over
the 445 supply-chain assets, `L = -Σ(replacement costs + business disruption) /
Σ asset value`, per Monte Carlo run, in percent; split into a direct part
(replacement costs and own downtime) and a supply-chain part (upstream and
downstream shocks). Q5 and Q1 are the 5% and 1% quantiles of `L`; ES is the
mean of the runs at or below the 1% quantile; intervals are 90% percentile
bootstrap intervals (2,000 resamples, fixed seed).

| Output | Experiments | Code |
|---|---|---|
| `results/tables/table1_protection_scenario.{csv,tex}` | `*_25_inventory_*_protection` | `analysis/tables.py` |
| `results/tables/table2_tail_composition.{csv,tex}` | same | `analysis/tables.py` |
| `results/tables/table3_adaptation.{csv,tex}` | `ssp585_25_inventory_low_protection_*` | `analysis/tables.py` |
| `results/tables/table4_inventory.{csv,tex}` | `ssp585_{5,25,50}_inventory_*` | `analysis/tables.py` |
| `results/tables/tableS_sensitivity.{csv,tex}` | `*_downtime_cap_*`, `*_coupling_prior_*`, `*_tc_percentile_*` | `analysis/tables.py` |
| `results/tables/numbers.tex` | all of the above | key numbers as LaTeX macros (slides) |
| `results/figures/network_map.pdf` | inputs only | `analysis/figures.py` |
| `results/figures/hazard_exposure.pdf` | inputs only (Natural Earth outlines via cartopy) | `analysis/figures.py` |
| `results/figures/vulnerability.pdf` | inputs only | `analysis/figures.py` |
| `results/figures/climate_scenarios.pdf` | inputs only | `analysis/figures.py` |
| `results/figures/loss_distribution.pdf` | Tables 1-2 experiments | `analysis/figures.py` |
| `results/figures/tail_composition.pdf` | `ssp585_25_inventory_*_protection` | `analysis/figures.py` |
| `results/figures/adaptation.pdf` | Table 3 experiments | `analysis/figures.py` |
| `results/figures/inventory.pdf` | Table 4 experiments | `analysis/figures.py` |
| `results/figures/sensitivity.pdf` | sensitivity experiments | `analysis/figures.py` |

Figures follow the house style in `analysis/style.py` (QuantMinds deck) and
are sized 1:1 for the slides in `slides/` (`make slides`); the figures are
copied to `slides/figures/`. The Fani and Hudhud backtests are still to be
rebuilt as scripts.

---

## 7. References

- Aznar-Siguan, G. and Bresch, D. N. (2019). CLIMADA v1: a global weather and climate risk assessment platform. *Geoscientific Model Development* 12, 3085–3097.
- Global Energy Monitor. Global Coal Plant Tracker; Global Coal Mine Tracker; Global Coal Terminals Tracker. https://globalenergymonitor.org
- Harrigan, S. et al. (2020). GloFAS-ERA5 operational global river discharge reanalysis 1979–present. *Earth System Science Data* 12, 2043–2060.
- Alfieri, L. et al. (2023). GIRI global flood hazard model. Global Infrastructure Resilience Index, CDRI / UNEP-GRID. https://giri.unepgrid.ch
- Huizinga, J., de Moel, H. and Szewczyk, W. (2017). *Global flood depth-damage functions: methodology and the database with guidelines*. JRC Technical Report EUR 28552 EN.
- Jewson, S. (2021). Conversion of the Knutson et al. (2020) tropical cyclone climate change projections to risk model baselines. *Journal of Applied Meteorology and Climatology* 60, 1517–1530.
- Kerkhofs, R. et al. (2025). An asset-level analysis of financial tail risks under extreme weather events. *Environmental Research: Climate* 4, 025009.
- Knapp, K. R. et al. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the American Meteorological Society* 91, 363–376.
- Knutson, T. et al. (2020). Tropical cyclones and climate change assessment. Part II: Projected response to anthropogenic warming. *Bulletin of the American Meteorological Society* 101, E303–E322.
- Lehner, B. and Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. *Hydrological Processes* 27, 2171–2186.

## Licence

Code: MIT (see `LICENSE`). Data: see the licence column in section 2.
