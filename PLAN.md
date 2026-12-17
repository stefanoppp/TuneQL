# PLAN

Build an end-to-end MLOps **walking skeleton** with a tiny model first, then swap in
the real text-to-SQL fine-tune. Every phase ends with something runnable and a short
review before moving on.

Status: ⬜ not started · 🟨 in progress · ✅ done · — dropped

| # | Phase | Status |
|---|---|---|
| 0 | Foundations | ✅ |
| 1 | Data + DVC | ✅ |
| 2 | Training (LoRA) + MLflow tracking | ✅ |
| 3 | Evaluation | ✅ |
| 4 | Model registry + Hugging Face Hub | ✅ |
| 5 | Serving: FastAPI + guardrails (5a), vLLM + Docker (5b) | ✅ |
| 6 | Observability | — |
| 7 | Orchestration: ZenML | 🟨 |
| 8 | CI: GitHub Actions | 🟨 |
| 9 | Online evaluation: shadow + canary (optional) | ⬜ |
| 10 | Model-agnostic FTI pipelines (Qwen2.5-Coder-1.5B) | ✅ |

---

## Phase 0 — Foundations ✅

uv + `pyproject.toml` (Python 3.12; system 3.14 is too new for the ML stack), ruff,
pytest, Makefile with the full target contract, README with Mermaid diagram and cloud
mapping. Local pre-commit hooks were used until phase 8 moved the checks to CI.

- [x] `make setup && make test` passes from a fresh clone; `make lint` is clean.
- [x] `.env` is gitignored; `.env.example` holds variable names only.

## Phase 1 — Data + DVC ✅

`gretelai/synthetic_text_to_sql` (Apache-2.0, pinned commit). Question + schema are the
input, gold SQL the target, sample rows are for evaluation only. Read-only SQL that runs
on SQLite; test examples also need data and a non-empty result. Profiles `smoke`
(1,000 / 200 / 200) and `full` (66,870 / 1,000 / 3,071). Details in `data/README.md`.

- [x] License and column decisions recorded in `data/README.md`.
- [x] Original files unchanged in `data/raw/` (DVC `download`); derived data only in `data/processed/`.
- [x] Cleaning: missing fields, duplicates, train/test contamination.
- [x] Splits stratified by query complexity (scikit-learn), seeded.
- [x] A forced re-run of `make data` is byte-identical (same md5 as `dvc.lock`).
- [x] Cleaning and splitting unit-tested; prompt versioned in `prompts/` and shared by training and serving.

## Phase 2 — Training (LoRA) + MLflow tracking ✅

LoRA via TRL `SFTTrainer`, loss on the SQL answer only. **Why LoRA:** a 7B-class full
fine-tune would need ~112 GB; LoRA fits 16 GB, gives small adapters per version and
multi-adapter serving in vLLM. Train inputs: mean 105 tokens, p95 153, max 289.

- [x] 0.5B skeleton trains in 36 s, peak 1.89 GB VRAM; adapter 35 MB.
- [x] MLflow logs params, loss and learning-rate curves, git commit, data version, prompt version.
- [x] All hyperparameters in `params.yaml`; validation split, 5% warmup + cosine decay.

## Phase 3 — Evaluation ✅

- [x] `make eval`: execution accuracy and exact match on the frozen test set, base vs fine-tuned.
- [x] Markdown report (`reports/<profile>/eval.md`) logged to MLflow; breakdown by complexity; McNemar test.
- [x] Scoring unit-tested without a model. Skeleton result: 42.0% → 52.5% (p = 0.001).

## Phase 4 — Model registry + Hugging Face Hub ✅

- [x] MLflow registry behind a quality gate (must beat the base model); aliases `candidate` / `production`.
- [x] Auto-generated model card (dataset, hyperparameters, metrics, lineage, limitations, license).
- [x] `make publish` is a dry run unless `CONFIRM=1`; credentials from env vars only; refuses to reuse a tag.
- [x] One Hub repo: `full` → `main` (tags `vN`), `smoke` → `smoke` (tags `smoke-vN`).

## Phase 5 — Serving ✅

Ports and adapters: `core/` (prompt, output parsing, guardrails), the `SQLGenerator` port
with `local` / `vllm` / `fake` backends, a thin FastAPI layer over an HTTP-agnostic
`SQLService`. No health endpoint (decision).

**5a — FastAPI**
- [x] `POST /v1/generate` returns SQL, model id, prompt version, latency, token usage.
- [x] Guardrails (sqlglot read-only allow-list, input limits) → 422; timeout → 504; backend failure → 503.
- [x] One error format with code and request id; JSON logs without user content; tested with fake backends.

**5b — vLLM + Docker Compose** (Docker 29.10, Compose 5.8, NVIDIA toolkit 1.20)
- [x] `make up`: MLflow v3.18.1 + vLLM v0.35.0 (LoRA `text2sql`, 40% VRAM) + API, localhost ports, model read from `params.yaml`.
- [x] API image: multi-stage, non-root, no torch (checked by tests).
- [x] `make parity`: 47/50 = 94% identical SQL (threshold 90%); API 88 ms per request.

## Phase 6 — Observability (dropped)

No Prometheus / Grafana. The structured JSON logs from 5a are enough and any log backend
(Loki, CloudWatch, Cloud Logging) can ingest them.

## Phase 7 — Orchestration: ZenML 🟨

**Why ZenML over Prefect:** its stacks let the same pipelines run later on Vertex AI or
SageMaker Pipelines. It only orchestrates: DVC keeps the data, MLflow the runs and registry.

- [x] `make pipeline` runs both profiles end to end (smoke 58 s; full 17 min 24 s, 0.5B at 61.8%).
- [x] Existing modules reused as steps; only free, local ZenML features.
- [ ] Dashboard checked to show each run and step.
- [ ] A failed step (e.g. quality gate) checked to stop the pipeline with a clear error.

## Phase 8 — CI: GitHub Actions 🟨

`.github/workflows/ci.yml` on every pull request and push to `main`: only what proves
the project still works. Pre-commit removed.

- [x] Install from `uv.lock` (fails if it is out of sync), compile every module, run the
  test suite (mocked model, no GPU).
- [ ] Green run on a pull request.
- [ ] Branch protection on `main` requires the CI check (GitHub settings).

## Phase 9 — Online evaluation (optional) ⬜

Release a new adapter version without risking production.

- [ ] Request/response logging (no sensitive data) for future training data.
- [ ] Shadow mode: `v2` answers a copy of the traffic; only `v1` answers are returned.
- [ ] Canary: configurable traffic share to `v2` with vLLM multi-LoRA.
- [ ] Logs carry the adapter version to compare errors, latency and rejections.

## Phase 10 — Model-agnostic FTI pipelines ✅

Changing the base model is a `params.yaml` edit, and the code follows the FTI split:
feature, training and inference pipelines talk only through storage (DVC data, MLflow
registry), so each can be rerun or ported on its own. Base model moved to
**Qwen2.5-Coder-1.5B-Instruct** (Apache-2.0, pinned `2e1fd39`); 0.5B outputs deleted,
its 61.8% kept as a README baseline.

- [x] Only `params.yaml` names the model (`name`, `revision`, `license`, `dtype`); a test fails on model ids in `src/`.
- [x] Registry name, model card and serving derive from it; one model loader (`modeling.py`).
- [x] Import-boundary tests: pipelines never import each other; the API image stays torch-free.
- [x] ZenML split into feature and training pipelines.
- [x] Coder-1.5B: smoke 62.5%; full **65.8%** vs base 49.4% (train 42 min, 5.2 GB VRAM). Published as `v1`.

---

## Later: the real use case

Larger base model with QLoRA (16 GB), real dataset, SFT → DPO. Keep the data format open
to a future rioplatense Spanish dataset (SomosNLP).
