.PHONY: install lint types test test-fast eval baseline experiments validate graph serve clean

PY ?= python

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check .

types:
	mypy

test:
	pytest -q

test-fast:
	pytest -q -m "not integration"

validate:
	deskgraph validate

eval:
	deskgraph eval --gate --out eval_reports/local.json --markdown eval_reports/local.md

baseline:
	deskgraph eval --update-baseline

experiments:
	$(PY) experiments/chunking_sweep.py
	$(PY) experiments/embedding_comparison.py

graph:
	deskgraph graph

serve:
	deskgraph serve-mcp

clean:
	rm -rf .chroma .pytest_cache .mypy_cache .ruff_cache
