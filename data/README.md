# Data

| Folder | Content | Versioned |
|---|---|---|
| `raw/` | Source data exactly as obtained from the provider | yes |
| `processed/` | Data constructed by code or by hand by the authors | yes |
| `external/` | Downloaded (`scripts/download_data.py`), or rebuilt (`scripts/build_tc_event_set.py`) inputs; `external/giri/` caches the GIRI responses | no |

- Provenance and licences of every file: section 2 of the top-level `README.md`.
- All file locations used by the code are defined in `src/prisk/paths.py`.
- To point the code at another copy of the data, set the environment variable
  `PRISK_ROOT` to the directory that contains `data/` and `results/`.

## Checksums

- `scripts/download_data.py` verifies every downloaded file against a
  SHA-256 checksum.
- `processed/flood_depths/flood_depths.csv` is extracted from the GIRI flood
  hazard maps by `scripts/extract_flood_depths.py`; its manifest records the
  coverages, the buffer, the extraction date and the file's SHA-256. The raw
  responses are cached per asset location in `external/giri/`.
- The files in `raw/` and `processed/supply_chains/` are byte-identical to the
  copies the original code read from the `kuleuven-prisk` S3 bucket
  (verified 2026-11-06). `processed/tc_event_set/` and
  `processed/alpha_params_tc.xlsx` were rebuilt for the revision.
- `.gitattributes` keeps git from changing line endings in `data/`, so the
  checksums stay valid.

## Tropical cyclone event set

`scripts/build_tc_event_set.py` builds the event set from the latest IBTrACS
release with CLIMADA:

1. Read every North Indian Ocean storm of the seasons 1980 to the last complete
   season (`TCTracks.from_ibtracs_netcdf`, basin `NI`, `estimate_missing=True`).
   1980 marks the satellite era, in which the basin's record is reliable. The
   current season is excluded because its storms still carry provisional ids
   and tracks.
2. Interpolate the tracks to a 1-hour time step.
3. Generate 10 synthetic tracks per storm with CLIMADA's random-walk
   perturbation and land decay (`calc_perturbed_trajectories`, seed 54).
4. Estimate the annual rate of storms per category from the historical storms.
   The cyclone simulator (`src/prisk/tropical_cyclone/tc.py`) draws storms
   from these rates and samples their tracks from the catalogue.

Versioned outputs, in `processed/tc_event_set/`:

| File | Content |
|---|---|
| `catalogue.parquet` | one row per track: storm id, name, category, start time and position |
| `annual_rates.csv` | annual rate of storms per category |
| `manifest.json` | CLIMADA version, IBTrACS file, issue date and SHA-256, seasons, seed |

The full tracks (`external/tc_tracks/<sid>.pkl`, ≈ 190 MB) are not versioned.
`external/tc_tracks/impacts_<key>.npz` caches the track points and the wind
speed at every asset for all tracks (computed once by `make simulate`; `<key>`
identifies the asset locations).
`make data` rebuilds them from the IBTrACS release and settings in the
manifest, and checks them against the catalogue
(`python scripts/build_tc_event_set.py --skip-existing`).

- IBTrACS is reissued regularly, and older releases are not kept online. To
  rebuild the event set exactly, use the archived copy of the release in the
  manifest: `python scripts/build_tc_event_set.py --ibtracs-file <file>`.
- `make event-set` builds a new event set from the latest release. Rerun
  `make calibrate` afterwards.

## Cyclone–flood coupling

`scripts/calibrate_tc_flood.py` estimates, for every river basin, the factor
`alpha` by which the flood rate rises in the 5 days after a cyclone enters the
basin. It uses the historical storms of the event set and the daily discharge
record, over the period both cover (1980–2015). The model and the estimator
are documented in `src/prisk/flood/tc_coupling.py`. Output:
`processed/alpha_params_tc.xlsx`, with the sheets `alpha` (per basin),
`tc_hits` (every historical cyclone entry into a basin) and `meta` (settings).
