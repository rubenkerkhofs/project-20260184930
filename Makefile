# Replication pipeline. Run `make help` for an overview.
PYTHON     ?= python
JOBS       ?=            # empty: the runner picks one worker per core (memory permitting)

.PHONY: case-studies calibration coverage help all data flood-depths event-set calibrate calibrate-sensitivity rankings simulate tables figures results smoke test lint status archive paper paper-diff slides clean rail

help:            ## show this overview
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | sed "s/:.*##/\t/"

all: data simulate results   ## full replication: data -> simulations -> tables and figures

data:            ## download and verify external input data, rebuild cyclone tracks
	$(PYTHON) scripts/download_data.py
	$(PYTHON) scripts/build_tc_event_set.py --skip-existing

rail:            ## rail routes of the supply links from OpenStreetMap (data/processed/rail/; 1.7 GB download)
	$(PYTHON) scripts/build_rail_network.py

flood-depths:    ## extract GIRI river-flood depths at the assets (data/processed/flood_depths/)
	$(PYTHON) scripts/extract_flood_depths.py

event-set:       ## rebuild the cyclone event set from the latest IBTrACS release
	$(PYTHON) scripts/build_tc_event_set.py

calibrate:       ## re-estimate the cyclone-flood coupling (data/processed/alpha_params_tc.xlsx)
	$(PYTHON) scripts/calibrate_tc_flood.py

calibrate-sensitivity: ## coupling with other prior strengths (data/processed/tc_coupling_sensitivity/)
	mkdir -p data/processed/tc_coupling_sensitivity
	for k in 0.5 1 5 10; do $(PYTHON) scripts/calibrate_tc_flood.py --prior-strength $$k \
	    --output data/processed/tc_coupling_sensitivity/alpha_prior_$$k.xlsx; done

rankings:        ## train the own-loss and systemic protection rankings (data/processed/protection_rankings/)
	$(PYTHON) scripts/train_protection_rankings.py

simulate:        ## run all Monte Carlo experiments in config/experiments.yaml
	$(PYTHON) scripts/run_experiments.py $(if $(JOBS),--jobs $(JOBS))

tables:          ## tables of the paper from the results (results/tables/, incl. numbers.tex for the slides)
	$(PYTHON) -m analysis.tables
	$(PYTHON) -m analysis.adaptation

figures:         ## figures of the paper and slides (results/figures/, slides/figures/)
	$(PYTHON) -m analysis.figures
	$(PYTHON) -m analysis.paper_figures

calibration:     ## model output against observed data (results/calibration/, results/tables/calibration.tex)
	$(PYTHON) -m analysis.calibration

coverage:        ## network coverage against the GEM trackers (results/tables/coverage.tex; needs data/raw/gem/)
	$(PYTHON) -m analysis.coverage

case-studies:    ## Hudhud 2014 and Fani 2019 replayed through the base model (results/case_studies/, results/tables/case_*.tex)
	$(PYTHON) -m analysis.case_studies

results: tables calibration coverage figures   ## all tables, calibration comparisons and figures

smoke:           ## one short Monte Carlo run, to check that the pipeline works end to end
	$(PYTHON) scripts/run_experiments.py -e present_25_inventory_low_protection --n-seeds 1

test:            ## unit and smoke tests
	$(PYTHON) -m pytest

lint:            ## static checks (ruff)
	$(PYTHON) -m ruff check src scripts tests analysis

status:          ## which experiment results are current, stale or missing
	$(PYTHON) scripts/run_experiments.py --status

archive:         ## replication archive for Zenodo (dist/zenodo/), needs complete results
	$(PYTHON) scripts/build_archive.py

paper:           ## build the manuscript and the supplementary information with tectonic (paper/main.pdf, paper/si.pdf)
	cd paper && tectonic main.tex && tectonic si.tex

paper-diff:      ## tracked-changes PDF against the submitted version (needs latexdiff)
	@command -v latexdiff >/dev/null || { echo "latexdiff not found (brew install latexdiff, or tlmgr install latexdiff)"; exit 1; }
	@# TODO boxes hidden; tables and floats shown as blocks (new version only); URL text fragments of the
	@# submitted version (#:~:text=...) trimmed, they break inside the deletion markup
	cd paper && sed 's/\\showtodostrue/\\showtodosfalse/' main.tex > .main-notodo.tex \
	  && python3 -c "import re,sys; sys.stdout.write(re.sub(r'#:~:text=[^}]*', '', open('submitted/main.tex').read()))" > .submitted-urlfix.tex \
	  && latexdiff --graphics-markup=0 --math-markup=0 \
	     --config="PICTUREENV=(?:picture|DIFnomarkup|sidewaystable|table|tabular|algorithm|algorithmic)[\w\d*@]*" \
	     .submitted-urlfix.tex .main-notodo.tex > main-diff.tex \
	  && rm .main-notodo.tex .submitted-urlfix.tex && tectonic main-diff.tex

slides:          ## build the slide deck with tectonic (slides/main.pdf); run `make results` first
	cd slides && tectonic main.tex

clean:           ## remove all generated results (keeps downloaded data)
	rm -rf results
