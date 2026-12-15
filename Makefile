# Entry points for the whole project. Every command runs inside the uv-managed
# virtual environment, so nobody needs to activate it manually.

.DEFAULT_GOAL := help

# Keep Hugging Face downloads inside the project and turn off its telemetry.
export HF_HOME := $(CURDIR)/.cache/huggingface
export HF_HUB_DISABLE_TELEMETRY := 1
# Keep ZenML's config and local stores inside the project and turn off its telemetry.
export ZENML_CONFIG_PATH := $(CURDIR)/.cache/zenml
export ZENML_ANALYTICS_OPT_IN := false
# Local MLflow store. `make up` serves this same store at http://localhost:5000.
export MLFLOW_TRACKING_URI := sqlite:///$(CURDIR)/mlflow.db

# Credentials: copied from .env.example into .env (gitignored). In CI they are
# injected as secrets, so the "-" lets make run without the file.
-include .env
export HF_TOKEN HF_REPO_ID HF_SPACE_ID

# API port (vLLM uses 8000 and MLflow 5000).
API_PORT ?= 8080

# smoke = small sample, ~2 min end to end; full = every usable example (see params.yaml).
PROFILE ?= smoke

.PHONY: help setup lint format test data train mlflow zenml eval charts register publish space pipeline reset-mlflow serve up down logs parity

help: ## Show available targets
	@grep -E '^[a-z-]+:.*##' $(firstword $(MAKEFILE_LIST)) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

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
	uv run python -m text2sql.training_pipeline.train --profile $(PROFILE)

mlflow: ## Open the MLflow UI at http://localhost:5000 without Docker (stop `make up` first)
	uv run mlflow ui --port 5000

zenml: ## Open the ZenML dashboard at http://127.0.0.1:8237 (Ctrl+C to stop)
	uv run zenml login --local --blocking

eval: ## Compare base vs fine-tuned on the test set, write reports/$(PROFILE)/eval.md
	uv run python -m text2sql.training_pipeline.evaluate --profile $(PROFILE)

charts: ## Draw the evaluation charts for the README into docs/assets/results/
	uv run python -m text2sql.training_pipeline.charts --profile $(PROFILE)

register: ## Register the adapter in MLflow if it beats the base model
	uv run python -m text2sql.training_pipeline.register --profile $(PROFILE)

publish: ## Dry-run upload of the production model to the Hub (CONFIRM=1 to upload)
	uv run python -m text2sql.inference_pipeline.publish --profile $(PROFILE) $(if $(CONFIRM),--confirm)

space: ## Dry-run build of the Gradio demo Space (CONFIRM=1 to upload, ADAPTER_REVISION=vN to pin)
	uv run python -m text2sql.inference_pipeline.space $(if $(ADAPTER_REVISION),--adapter-revision $(ADAPTER_REVISION)) $(if $(CONFIRM),--confirm)

pipeline: ## Run data -> train -> eval -> register as a ZenML pipeline
	uv run python -m text2sql.orchestration.pipeline --profile $(PROFILE)

serve: ## Run the API at http://localhost:$(API_PORT)/docs (API_INFERENCE_BACKEND=local|vllm|fake)
	uv run uvicorn text2sql.inference_pipeline.api.app:create_app --factory --host 127.0.0.1 --port $(API_PORT)

# --- Cleanup (deletes files; everything removed here can be regenerated) ---

reset-mlflow: ## Delete the local MLflow store: ALL runs, metrics and registry versions
	rm -rf mlflow.db mlruns

# --- Serving stack (Docker Compose): MLflow + vLLM + API ---

# compose.yaml reads the base model from params.yaml through these variables, so the
# served model can never drift from the trained one. Evaluated only when used.
model_param = $(shell uv run --frozen python -c "import yaml; print(yaml.safe_load(open('params.yaml'))$(1))")
COMPOSE = PROJECT_DIR=$(CURDIR) HOST_UID=$$(id -u) HOST_GID=$$(id -g) PROFILE=$(PROFILE) API_PORT=$(API_PORT) \
	BASE_MODEL=$(call model_param,['model']['name']) \
	BASE_MODEL_REVISION=$(call model_param,['model']['revision']) \
	LORA_RANK=$(call model_param,['train']['lora']['r']) \
	docker compose

up: ## Start MLflow (:5000), vLLM (:8000) and the API serving the $(PROFILE) adapter
	@test -f models/$(PROFILE)/adapter/adapter_config.json || \
		{ echo "No adapter in models/$(PROFILE)/adapter: run 'make train PROFILE=$(PROFILE)' first."; exit 1; }
	$(COMPOSE) up --detach --build --wait --wait-timeout 900
	@echo "API: http://localhost:$(API_PORT)/docs  MLflow: http://localhost:5000"

down: ## Stop the stack (keeps the downloaded model weights)
	$(COMPOSE) down

logs: ## Follow the logs of the running stack (Ctrl+C to stop)
	$(COMPOSE) logs --follow

parity: ## Check vLLM answers match the local backend on test data (needs `make up`)
	uv run python -m text2sql.inference_pipeline.parity --profile $(PROFILE)
