# Entry points for the whole project. Every command runs inside the uv-managed
# virtual environment, so nobody needs to activate it manually.

.DEFAULT_GOAL := help

# Keep Hugging Face downloads inside the project and turn off its telemetry.
export HF_HOME := $(CURDIR)/.cache/huggingface
export HF_HUB_DISABLE_TELEMETRY := 1
# Keep ZenML's config and local stores inside the project and turn off its telemetry.
export ZENML_CONFIG_PATH := $(CURDIR)/.cache/zenml
export ZENML_ANALYTICS_OPT_IN := false
# Local MLflow store (a Docker MLflow server replaces it in phase 5).
export MLFLOW_TRACKING_URI := sqlite:///$(CURDIR)/mlflow.db

# Credentials: copied from .env.example into .env (gitignored). In CI they are
# injected as secrets, so the "-" lets make run without the file.
-include .env
export HF_TOKEN HF_REPO_ID

# smoke = small sample, ~2 min end to end; full = every usable example (see params.yaml).
PROFILE ?= smoke

.PHONY: help setup lint format test data train mlflow zenml eval register publish pipeline clean-legacy reset-mlflow serve up down

help: ## Show available targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup: ## Create the virtual env, install git hooks, initialize ZenML
	uv sync
	uv run pre-commit install
	uv run zenml init

lint: ## Check style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix style issues
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the test suite
	uv run pytest

data: ## Copy the original dataset to data/raw, clean it into data/processed/$(PROFILE)
	uv run dvc repro prepare@$(PROFILE)
	uv run dvc push

train: ## Fine-tune the base model with LoRA, log the run to MLflow
	uv run python -m text2sql.train --profile $(PROFILE)

mlflow: ## Open the MLflow UI at http://localhost:5000
	uv run mlflow ui --port 5000

zenml: ## Open the ZenML dashboard at http://127.0.0.1:8237 (Ctrl+C to stop)
	uv run zenml login --local --blocking

eval: ## Compare base vs fine-tuned on the test set, write reports/$(PROFILE)/eval.md
	uv run python -m text2sql.evaluate --profile $(PROFILE)

register: ## Register the adapter in MLflow if it beats the base model
	uv run python -m text2sql.register --profile $(PROFILE)

publish: ## Dry-run upload of the production model to the Hub (CONFIRM=1 to upload)
	uv run python -m text2sql.publish --profile $(PROFILE) $(if $(CONFIRM),--confirm)

pipeline: ## Run data -> train -> eval -> register as a ZenML pipeline
	uv run python -m text2sql.pipeline --profile $(PROFILE)

# --- Cleanup (deletes files; everything removed here can be regenerated) ---

clean-legacy: ## Delete outputs from before profiles existed (data/processed/*.jsonl, models/adapter, reports/eval.md)
	rm -f data/processed/train.jsonl data/processed/test.jsonl data/processed/stats.json data/processed/.gitignore
	rm -rf models/adapter
	rm -f reports/eval.md reports/predictions.jsonl

reset-mlflow: ## Delete the local MLflow store: ALL runs, metrics and registry versions
	rm -rf mlflow.db mlruns

# --- Targets implemented in later phases (see PLAN.md) ---

serve: ## Run the API locally (phase 5)
	@echo "Not implemented yet: phase 5 (see PLAN.md)"

up: ## Start the full stack with Docker Compose (phase 5)
	@echo "Not implemented yet: phase 5 (see PLAN.md)"

down: ## Stop the full stack (phase 5)
	@echo "Not implemented yet: phase 5 (see PLAN.md)"
