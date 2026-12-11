# Reproduce the whole project:  make all
# Each target is a file, so make only reruns steps whose inputs changed.
# Step 2 (CPS download) needs IPUMS_API_KEY in .env and takes 20-60 minutes the first time.

PY      := uv run python
SRC     := src/llm_exposure
EXPO    := data/derived/exposure_occ2010.csv
CPS     := data/derived/cps_person_month.parquet
PANEL   := data/derived/panel_occ_month.parquet
RESULTS := data/derived/results.json
PAPER   := paper/main.pdf

.PHONY: all data results paper test lint clean

all: $(PAPER)

data: $(PANEL)
results: $(RESULTS)
paper: $(PAPER)

$(EXPO): scripts/01_crosswalk.py $(SRC)/crosswalk.py $(wildcard data/raw/crosswalks/*)
	$(PY) scripts/01_crosswalk.py

# The download is slow, needs a key and is not deterministic (IPUMS adds months), so it runs
# only when the file is missing. To force a new download, delete the file or run the script.
# EXTRACT=N uses existing extract N (the paper used EXTRACT=1): its raw files in
# data/raw/cps/ if present, otherwise a re-download. Without it, a new extract is submitted.
$(CPS):
	$(PY) scripts/02_extract.py $(if $(EXTRACT),--id $(EXTRACT))

$(PANEL): scripts/03_panel.py $(SRC)/panel.py $(SRC)/config.py $(CPS) $(EXPO)
	$(PY) scripts/03_panel.py

$(RESULTS): scripts/04_results.py $(SRC)/results.py $(SRC)/models.py $(PANEL)
	$(PY) scripts/04_results.py

$(PAPER): scripts/05_paper.py $(RESULTS) paper/main.tex $(wildcard paper/sections/*.tex) paper/references.bib
	$(PY) scripts/05_paper.py

test:
	uv run pytest -q

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

# Removes generated outputs only. Never touches data/raw or the CPS download.
clean:
	rm -f $(RESULTS) paper/tables/*.tex paper/figures/*.pdf $(PAPER)
	cd paper && latexmk -C main.tex
