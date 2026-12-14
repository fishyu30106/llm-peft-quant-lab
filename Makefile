PYTHON ?= python3
DATA_DIR ?= data
RESULTS_DIR ?= results
FIGURES_DIR ?= figures
REPORTS_DIR ?= reports/generated

.PHONY: help test lint analyze verify-data

help:
	@echo "make test          Run the CPU test suite (pytest)"
	@echo "make lint          Run ruff on src/, tests/ and examples/"
	@echo "make analyze       Rebuild summary tables and figures from $(RESULTS_DIR)/"
	@echo "make verify-data   Check split manifest and prediction files against recorded digests"

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests examples

analyze:
	$(PYTHON) src/analyze_and_plot.py --results_dir $(RESULTS_DIR) --figures_dir $(FIGURES_DIR) --output_dir $(REPORTS_DIR)

verify-data:
	$(PYTHON) -m src.data_utils --data_dir $(DATA_DIR) --results_dir $(RESULTS_DIR)
