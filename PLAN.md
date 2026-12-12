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
| 5 | Serving: vLLM + FastAPI + guardrails | ⬜ |
| 6 | Observability: Prometheus + Grafana | ⬜ |
| 7 | Orchestration: ZenML | 🟨 |
| 8 | CI: GitHub Actions | ⬜ |
| 9 | Online evaluation: shadow + canary (optional) | ⬜ |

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
- [x] `make pipeline` runs data → train → eval → register (basic Makefile chain; ZenML in phase 7).

## Phase 5 — Serving: vLLM + FastAPI + guardrails

Requires Docker + NVIDIA Container Toolkit.

**Acceptance criteria**
- [ ] `make up` starts MLflow, vLLM (with the LoRA adapter) and the API.
- [ ] `GET /health` returns 200; `POST /generate` returns SQL.
- [ ] Guardrails: non-read-only SQL (e.g. `DROP TABLE`) is rejected (sqlglot); input/output length limits; timeouts.
- [ ] API tests run with a mocked vLLM client.

## Phase 6 — Observability

**Acceptance criteria**
- [ ] Prometheus scrapes the API; Grafana dashboard provisioned from code.
- [ ] Dashboard shows request latency p95, error rate, tokens generated.
- [ ] Structured JSON logs.

## Phase 7 — Orchestration (ZenML)

**Why ZenML (Apache-2.0) over Prefect:** Prefect is lighter, but ZenML's *stacks* let the
same pipeline code run locally and later on Vertex AI Pipelines or SageMaker Pipelines by
switching the stack, which is exactly the planned cloud port. Its dashboard shows every
run, step, artifact and model lineage. Trade-off: more concepts (stacks, components,
materializers) and some overlap with DVC and MLflow, so ZenML only orchestrates: DVC
keeps versioning data and MLflow keeps tracking runs and the registry.

**Acceptance criteria**
- [ ] `make pipeline` runs data → train → eval → register as a ZenML pipeline, for both profiles.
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
- [ ] Grafana compares both versions (errors, latency, guardrail rejections).

---

## Later: the real use case
Pick the real base model (fits 16 GB with QLoRA), real dataset, SFT → DPO.
Keep the data format open to a future rioplatense Spanish dataset (SomosNLP).
