.PHONY: setup lint typecheck test check-claims train-sft train-rl train-router eval-gate helm-lint plot build

PYTHON ?= python

setup: ## Install package with dev extras (CPU-safe gate deps)
	$(PYTHON) -m pip install -e ".[dev]"

lint: ## Run ruff lint + format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck: ## Run mypy on src/
	$(PYTHON) -m mypy src/

test: ## Run test suite
	$(PYTHON) -m pytest -v

check-claims: ## Verify every README claim has a committed artifact
	$(PYTHON) scripts/check_claims.py

train-sft: ## SFT training stub (see posttrain_forge.cli)
	$(PYTHON) -m posttrain_forge.cli train-sft --device cpu

train-rl: ## RLVR/RL training stub (see posttrain_forge.cli)
	$(PYTHON) -m posttrain_forge.cli train-rl --device cpu

train-router: ## Router training stub (see posttrain_forge.cli)
	$(PYTHON) -m posttrain_forge.cli train-router --device cpu

eval-gate: check-claims ## Claim + eval gate
	$(PYTHON) -m posttrain_forge.cli eval-gate --device cpu

helm-lint: ## Lint Helm chart if present
	@if [ -d charts ]; then helm lint charts/*; else echo "helm-lint: no charts/ directory yet, skipping."; fi

plot: ## Regenerate figures from committed manifests in benchmarks/results/
	@echo "plot: figures are regenerated from committed CSV/JSON manifests; run 'make check-claims' afterwards."

build: ## Build sdist + wheel
	$(PYTHON) -m build
