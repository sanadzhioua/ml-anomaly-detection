PYTHON ?= python
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: setup lint test test-fast docs run generate train eval benchmark

setup:
	$(PYTHON) -m pip install -r requirements-lock.txt
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest -q

test-fast:
	$(PYTHON) -m pytest -q tests/test_pipeline.py

docs:
	$(PYTHON) -m mkdocs build --strict

run:
	$(PYTHON) -m src.cli run --config config.yaml --output results/demo

generate:
	$(PYTHON) -m src.cli generate --output data/raw/sysmon.parquet

train:
	$(PYTHON) -m src.cli train --config config.yaml --data data/raw/sysmon.parquet --output models

eval:
	$(PYTHON) -m src.cli eval --data data/raw/sysmon.parquet --models models --output results/eval

benchmark:
	$(PYTHON) -m src.cli benchmark --models models --data data/raw/sysmon.parquet --iterations 3
