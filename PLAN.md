# PLAN

Build an end-to-end MLOps **walking skeleton** with a tiny model first, then swap in
the real text-to-SQL fine-tune. Every phase ends with something runnable, a commit,
and a short review before moving on.

Status legend: ⬜ not started · 🟨 in progress · ✅ done

| # | Phase | Status |
|---|---|---|
| 0 | Foundations | ✅ |
| 1 | Data + DVC | ✅ |
| 2 | Training (LoRA) + MLflow tracking | ✅ |
| 3 | Evaluation | ✅ |
| 4 | Model registry + Hugging Face Hub (dry-run) | ✅ |
| 5 | Serving: FastAPI + guardrails (5a), vLLM + Docker (5b) | ✅ |
| 6 | Observability: dropped (JSON logs from 5a are enough) | — |
| 7 | Orchestration: ZenML | 🟨 |
| 8 | CI: GitHub Actions | ⬜ |
| 9 | Online evaluation: shadow + canary (optional) | ⬜ |
| 10 | Model-agnostic FTI pipelines (base model swap: Qwen2.5-Coder-1.5B) | ✅ |

---

## Phase 0 — Foundations

**Goal:** a clean, reproducible Python project that anyone can clone and test.

- `uv` + `pyproject.toml`, Python pinned to 3.12 (system Python 3.14 is too new for the ML stack).
- `ruff` (lint + format), `pytest`, `pre-commit` (including a private-key detector).
- `Makefile` exposing the full target contract; targets of future phases print which phase implements them.
- README with architecture diagram (Mermaid) and the SageMaker / Vertex AI mapping table.

**Acceptance criteria**
- [x] `make setup && make test` passes from a fresh clone.
- [x] `make lint` reports zero issues.
- [x] `pre-commit run --all-files` passes.
- [x] `.env` is gitignored; `.env.example` contains variable names only.

## Phase 1 — Data + DVC

**Goal:** a small, versioned, license-checked text-to-SQL dataset.

- Source: `gretelai/synthetic_text_to_sql` (Apache-2.0), pinned to a commit hash.
- Keep question + schema (model input), gold SQL (target), sample rows (evaluation only).
- Filters: read-only SQL that runs in SQLite; test examples also need data and a non-empty result.
- Train / validation / test splits; two profiles: `smoke` (1,000 / 200 / 200) and `full` (66,870 / 1,000 / 3,071).
- DVC stage `prepare` with a local remote; rejection counts as DVC metrics.

**Acceptance criteria**
- [x] Dataset license and column decisions recorded in `data/README.md`.
- [x] Original files kept unchanged in `data/raw/` (DVC `download` stage); derived data only in `data/processed/`.
- [x] Basic cleaning: missing fields, duplicates, train/test contamination check.
- [x] A forced re-run of `make data` produces byte-identical files (same md5 as `dvc.lock`).
- [x] Unit tests cover the cleaning rules (splitting, read-only check, SQLite execution, sampling).
- [x] Prompt template versioned in `prompts/` and shared by training and serving (`build_messages`).

## Phase 2 — Training (LoRA) + MLflow tracking

**Goal:** fine-tune Qwen2.5-0.5B-Instruct (Apache-2.0, revision pinned in `params.yaml`) with LoRA via TRL `SFTTrainer`.

**Why LoRA and not full fine-tuning:** full fine-tuning of the 0.5B skeleton would fit (~8 GB), but the
real 7B-class model would need ~112 GB, so only LoRA/QLoRA is viable on 16 GB. LoRA also gives
~20-35 MB adapters per version (vs ~1 GB) and multi-adapter serving in vLLM.

**Measured inputs (train set, Qwen tokenizer):** mean 105 tokens, p95 153, max 289; 105k tokens per epoch.
Loss is computed on the assistant answer only (prompt/completion format).

**Acceptance criteria**
- [x] `make train` finishes in < 5 min on the RTX 4080 Super, peak VRAM reported (36 s, 1.89 GB).
- [x] MLflow run logs params, loss curve, git commit hash, DVC data version, prompt version.
- [x] Adapter size < 50 MB (35 MB weights, 47 MB folder incl. tokenizer).
- [x] Config lives in one YAML file; no hard-coded hyperparameters in code.
- [x] Validation loss during training; 5% linear warmup + cosine decay; learning-rate and loss curves in MLflow.

## Phase 3 — Evaluation

**Goal:** reproducible comparison of base model vs fine-tuned adapter.

**Acceptance criteria**
- [x] `make eval` computes execution accuracy and exact match on the fixed test set.
- [x] Markdown report generated (`reports/eval.md`) and logged to MLflow.
- [x] Evaluation logic unit-tested without a model (pure scoring functions).

**Result (skeleton):** execution accuracy 42.0% → 52.5% (+10.5 pts), 30 fixed / 9 broken, McNemar p = 0.001.

## Phase 4 — Model registry + Hugging Face Hub

**Goal:** versioned models, with a publishing path that is safe by default.

**Acceptance criteria**
- [x] Adapter registered in the MLflow Model Registry with a version number, behind a quality gate (must beat the base model); aliases `candidate` / `production`.
- [x] Model card auto-generated (dataset, hyperparameters, metrics, lineage, limitations, license).
- [x] Publish script is dry-run by default; uploads only with `make publish CONFIRM=1`. Credentials (`HF_TOKEN`, `HF_REPO_ID`) come from env vars only.
- [x] One Hub repo, one branch per profile: `full` -> `main` (tags `vN`), `smoke` -> `smoke` (tags `smoke-vN`); the model card points at the exact release and flags smoke builds.
- [x] `make pipeline` runs data → train → eval → register (basic Makefile chain; ZenML in phase 7).

## Phase 5 — Serving: FastAPI + guardrails, then vLLM

**Architecture:** layered (ports and adapters). `core/` holds pure domain logic
(prompt, output parsing, guardrails); `inference/` defines the `SQLGenerator` port and
its backends (`local` transformers, `vllm` HTTP, `fake`); `api/` is a thin FastAPI
layer over an HTTP-agnostic `SQLService`. The package was reorganized into
`core / config / data / training / evaluation / registry / orchestration / inference / api`
with tests mirroring it. No health endpoint (dropped by decision).

### 5a — FastAPI backend (no Docker needed) ✅

**Acceptance criteria**
- [x] Layered refactor with no behavior change; `make test` and `make lint` green; `dvc.yaml` and `Makefile` updated.
- [x] `make serve` starts the API with the `local` backend (or `fake` / `vllm` via `API_INFERENCE_BACKEND`).
- [x] `POST /v1/generate` returns SQL, model id, prompt version, latency and token usage.
- [x] Guardrails: non-read-only SQL (`DROP`, DML behind a CTE, `PRAGMA`, `ATTACH`), multiple statements and invalid SQL rejected (422, sqlglot); input length limits (422); timeouts (504); backend failure (503).
- [x] One error format with a stable code and the request id; JSON logs without user content.
- [x] API, service and vLLM-client tests with fake / mocked backends (no GPU).

### 5b — vLLM + Docker Compose (validated; `make down` not run yet)

Requires Docker + NVIDIA Container Toolkit (verified: Docker 29.10, Compose 5.8, toolkit 1.20, GPU visible in containers).

**Structure**
- `compose.yaml`: `mlflow` (v3.18.1, same as the locked client; serves the existing `mlflow.db` + `mlruns/`, runs as the host user), `vllm` (`vllm/vllm-openai:v0.35.0`, base model + `models/<profile>/adapter` as LoRA `text2sql`, 40% of VRAM, healthcheck), `api` (built image, starts once vLLM is healthy). Ports bound to localhost.
- `make up` reads base model, revision and LoRA rank from `params.yaml` (single source of truth) and waits until the stack is healthy.
- `docker/api.Dockerfile`: multi-stage, uv, non-root. Dependencies split: project deps = API only; `ml` and `dev` dependency groups (default locally, skipped in the image).
- `make parity`: same test questions to the local backend and vLLM, agreement ≥ 90% (normalized SQL).

**Acceptance criteria**
- [x] `make up` starts MLflow, vLLM (with the LoRA adapter) and the API (all healthy; API 88 ms per request, DML rejected with 422). `make down` not run yet.
- [x] The API uses `API_INFERENCE_BACKEND=vllm`; `make parity` passes: 47/50 = 94% identical SQL (the 3 differences are real token flips, e.g. a different WHERE clause).
- [x] API Docker image without torch (checked by tests on `uv.lock` and on the import graph).

## Phase 6 — Observability (dropped)

Dropped by decision: no Prometheus or Grafana. Observability is the structured JSON
logs from phase 5a (request id, status, latency, error codes; no user content), which
any log backend (Loki, CloudWatch, Cloud Logging) can ingest.

## Phase 7 — Orchestration (ZenML)

**Why ZenML (Apache-2.0) over Prefect:** Prefect is lighter, but ZenML's *stacks* let the
same pipeline code run locally and later on Vertex AI Pipelines or SageMaker Pipelines by
switching the stack, which is exactly the planned cloud port. Its dashboard shows every
run, step, artifact and model lineage. Trade-off: more concepts (stacks, components,
materializers) and some overlap with DVC and MLflow, so ZenML only orchestrates: DVC
keeps versioning data and MLflow keeps tracking runs and the registry.

**Acceptance criteria**
- [ ] `make pipeline` runs data → train → eval → register as a ZenML pipeline, for both profiles. *(smoke: 2026-12-14, 58 s; full: 2026-12-15, 17 min 24 s, v1 at 61.8% execution accuracy)*
- [x] The existing modules are reused as steps; no logic is duplicated.
- [ ] ZenML dashboard runs locally and shows each run and step.
- [ ] A failed step (e.g. quality gate) stops the pipeline with a clear error.
- [x] Only free, open-source ZenML features are used (local orchestrator, local dashboard).

## Phase 8 — CI

**Acceptance criteria**
- [ ] GitHub Actions: lint, tests (mocked model), Docker image build, API smoke test.
- [ ] Green pipeline on a pull request.

## Phase 9 — Online evaluation (optional)

**Goal:** release a new adapter version without risking production.

**Acceptance criteria**
- [ ] API logs requests/responses (no sensitive data) for future training data.
- [ ] Shadow mode: `v2` answers a copy of the traffic, only `v1` answers are returned.
- [ ] Canary: configurable % of traffic routed to `v2`, using vLLM multi-LoRA.
- [ ] JSON logs carry the adapter version, so both can be compared (errors, latency, guardrail rejections).

## Phase 10 — Model-agnostic FTI pipelines

**Goal:** changing the base model is a `params.yaml` edit, and the code follows the
FTI split (feature / training / inference pipelines), each in its own package. The
base model moves from Qwen2.5-0.5B-Instruct to **Qwen2.5-Coder-1.5B-Instruct**
(Apache-2.0, not gated, pinned at `2e1fd397ee46e1388853d2af2c993145b0f1098a`; verified
on the Hub 2026-12-15). One model at a time: all 0.5B outputs (adapters, reports,
MLflow store, cached weights) were deleted by decision; its result is kept as a
baseline line in the README (61.8% execution accuracy on the full test set).

**Why FTI:** the three pipelines only talk through shared storage, never through
imports: the feature pipeline writes versioned examples (`data/processed`, DVC), the
training pipeline reads them and writes adapters to the model registry (MLflow), the
inference pipeline reads from the registry. Each can be rerun, scaled or ported to
the cloud on its own (SageMaker Processing / Training / Endpoints; Vertex AI
Pipelines / Custom Training / Endpoints).

**Structure** (existing modules moved, no logic duplicated)

```
src/text2sql/
  core/                 pure domain logic (sql, prompt, output, guardrails)
  config/               params.yaml, registry naming, API settings
  modeling.py           the only place that loads a base model + tokenizer
  tracking.py           lineage
  feature_pipeline/     download, prepare
  training_pipeline/    train, evaluate, metrics, report, register, model_card
  inference_pipeline/   api/, generators/ (base, local, vllm, fake, factory), parity, publish
  orchestration/        ZenML: feature pipeline + training pipeline; `make pipeline` runs both
```

**Acceptance criteria**
- [x] Switching the base model touches only `params.yaml` (`model.name`, `revision`, `license`, `dtype`); `tests/test_architecture.py` fails if a model id appears in `src/`.
- [x] Registry name derived from the base model: `text2sql-<model-slug>-lora[-<profile>]`.
- [x] Model card license and base model come from `params.yaml` (`model.license`, `data.license`).
- [x] One model loader (`modeling.py`) used by training, evaluation and the local backend.
- [x] Import-boundary test: the three pipelines never import each other; shared modules never import a pipeline; the API image still has no torch.
- [x] ZenML split into a feature pipeline and a training pipeline; the training pipeline fails early if the features are missing.
- [x] `make test` (120 tests) and `make lint` green; Makefile targets unchanged.
- [x] README: FTI section, updated layout, "Changing the base model".
- [x] `dvc repro` gives byte-identical processed data (same md5 in `dvc.lock`) after the module move.
- [x] `make pipeline` with Coder-1.5B: smoke 3 min (62.5%); full 46 min 24 s (train 42 min, peak 5.2 GB VRAM, eval 4 min): **65.8%** execution accuracy vs base 49.4% (0.5B baseline: 61.8%). Published to the Hub as `v1` on `main`, replacing the 0.5B release.

---

## Later: the real use case
Pick the real base model (fits 16 GB with QLoRA), real dataset, SFT → DPO.
Keep the data format open to a future rioplatense Spanish dataset (SomosNLP).
