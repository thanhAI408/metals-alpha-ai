.PHONY: setup dev api dashboard test lint format ingest train predict backtest up down clean

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	$(PYTHON) scripts/dev.py

api:
	$(PYTHON) -m uvicorn apps.backend.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	$(PYTHON) -m streamlit run apps/dashboard/Home.py --server.port 8501

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

ingest:
	$(PYTHON) -m metals_alpha_ai.cli ingest --fallback

train:
	$(PYTHON) -m metals_alpha_ai.cli train

predict:
	$(PYTHON) -m metals_alpha_ai.cli predict

backtest:
	$(PYTHON) -m metals_alpha_ai.cli backtest

up:
	docker compose up --build

down:
	docker compose down

clean:
	$(PYTHON) -c "import shutil; from pathlib import Path; [shutil.rmtree(p, ignore_errors=True) for p in [Path('data/processed'), Path('data/models'), Path('.pytest_cache'), Path('.ruff_cache')]]"
