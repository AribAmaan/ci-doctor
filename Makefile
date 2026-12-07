.PHONY: install test lint api dashboard mcp up sandbox-image eval eval-gate redteam clean

ifeq ($(OS),Windows_NT)
VENV_BIN := .venv/Scripts
PY_BOOT  := py -3.12
else
VENV_BIN := .venv/bin
PY_BOOT  := python3
endif
PYTHON ?= $(VENV_BIN)/python
PYTEST ?= $(VENV_BIN)/pytest
RUFF   ?= $(VENV_BIN)/ruff

install:
	$(PY_BOOT) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"
	cd apps/dashboard && npm install

lint:
	$(RUFF) check .

test:
	$(PYTEST) -v

api:
	$(PYTHON) -m uvicorn apps.api.main:app --reload --port 8000

dashboard:
	cd apps/dashboard && npm run dev

mcp:
	$(PYTHON) -m mcp_server.server

eval:
	$(PYTHON) -m evals.runner --all

eval-gate:
	$(PYTHON) -m evals.runner --subset 15 --min-fix-rate 0.80 --min-triage-acc 0.90

redteam:
	$(PYTHON) -m evals.redteam.runner

sandbox-image:
	docker build -f infra/Dockerfile.sandbox -t ci-doctor-sandbox:latest .

up:
	docker compose -f infra/docker-compose.yml up --build

clean:
	rm -rf .pytest_cache .ruff_cache data/ evals/runs/
