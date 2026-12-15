# NOTES

## 2026-12-15

### Progress
- README restructured (logo header, "How it works", quickstart in steps, annotated layout) via the new project skill `.claude/skills/readme-docs`.
- Hub publishing: one repo, one branch per profile (`full` -> `main`, tags `vN`; `smoke` -> `smoke`, tags `smoke-vN`). Model card points at the exact release and flags smoke builds. 112 tests pass, lint clean; smoke dry-run checked. Nothing uploaded yet.
- MLflow: the pre-profile model was renamed `text2sql-qwen2.5-0.5b-lora-legacy` (kept as history), so full versions start at v1.
- First full run (`make pipeline PROFILE=full`): 17 min 24 s (train 14 min 17 s, eval 2 min 54 s), peak VRAM 2.13 GB, eval loss 0.185. Execution accuracy 40.1% -> 61.8% on 3,071 test questions (fixed 809, broke 143, McNemar p = 1.9e-113). Registered as v1 `production`.

- Phase 10 (model-agnostic FTI): package split into `feature_pipeline`, `training_pipeline`, `inference_pipeline` (+ shared `core`, `config`, `modeling.py`, `tracking.py`); ZenML split into feature + training pipelines. Base model now set only in `params.yaml` (name, revision, license, dtype); registry name and model card derive from it. `tests/test_architecture.py` enforces import boundaries and no hard-coded model ids. 120 tests pass, lint clean.
- Base model switched to Qwen2.5-Coder-1.5B-Instruct (Apache-2.0, revision `2e1fd39`, verified on the Hub). All 0.5B outputs deleted by decision (adapters, reports, MLflow store, cached weights, vLLM `hf-cache` volume); its 61.8% kept as a README baseline.

- Coder-1.5B runs: smoke 3 min, 62.5% (base 50.0%); full 46 min 24 s (train 42 min 15 s, peak VRAM 5.19 GB, eval loss 0.156, eval 4 min 9 s): 65.8% execution accuracy (base 49.4%; fixed 646, broke 142, McNemar p = 1.6e-77). Processed data md5 unchanged after the module move.
- Hub: the 0.5B release had been published (`main`, tag `v1`). Its tag was deleted and the 1.5B full model published as `v1` on `main` (verified: tag and branch on the same commit, card names the 1.5B base). `publish.py` now refuses to reuse an existing tag instead of silently keeping the old one.
- During the full eval the desktop shell (quickshell) and Spotify segfaulted in Qt network code and restarted; no GPU/driver errors or OOM in the logs, the run was unaffected.

### Next session
- Serve the registry's `production` version with `make up` (vLLM volume was deleted: first start downloads the 1.5B weights, ~3 GB), then phase 8 (CI).
- Optional: speed up training with TRL `packing` and a larger batch (GPU sat at ~60-90%); evaluate with vLLM instead of `generate`.

## 2026-12-13 (phase 5b)

### Progress
- Environment verified: Docker 29.10 + Compose 5.8 (no sudo), NVIDIA Container Toolkit 1.20 (`nvidia` runtime), GPU visible in containers.
- Phase 5b built: `compose.yaml` (MLflow + vLLM v0.35.0 + API), `docker/api.Dockerfile`, `.dockerignore`, `make up` / `down` / `logs` / `parity`.
- Dependencies split: project deps are the API only (21 packages, no torch); training stack moved to the `ml` dependency group (installed by default with `uv sync`).
- MLflow in Docker serves the same `mlflow.db` + `mlruns/` the pipeline writes; `make mlflow` still works without Docker (not both at once: port 5000).
- Cleanup: removed `make clean-legacy` (no legacy outputs left), fixed a stale module path in `data/README.md`, `make help` now lists hyphenated targets, config test isolated from real `API_*` env vars. Dead-code scan of `src/`: no unused functions, classes or constants.
- Readability pass: duplicated helpers merged (`run_info.json` read/write in `tracking.py`, `RAW_DATA_DIR` in `config/params.py`, parity reuses `normalize_sql`); simpler `parity.py`; clearer lock-closure test helper.
- New tests: parity logic, no-torch API closure and imports, compose pinning/consistency. 106 tests pass, lint clean. Nothing was built or run with Docker yet.

### Results (2026-12-14)
- `make up`: MLflow, vLLM and API healthy; vLLM loaded the LoRA; API answered in 88 ms; `DELETE` request rejected with 422 `not_read_only`; JSON logs OK. Images take ~38 GB on disk (vLLM 36 GB).
- `make parity`: 47/50 = 94% identical SQL (threshold 90%): PASS.
- `make pipeline` (smoke): first successful ZenML run, 58 s. New adapter v3: 51.0% execution accuracy (base 41.5%, McNemar p = 0.004), kept as candidate because production v1 has 54.5% (gate works as designed).
- `make reset-mlflow` was not applied: old pre-profile versions are still in the registry.
- Gap confirmed: vLLM still serves the adapter it loaded at start (smoke v2), while `models/smoke/adapter` now holds v3 (candidate) and production is v1. Next: phase 5c, serve the `production` alias.

### Next session (original checklist)
- Run once (pulls the images, ~38 GB on disk; vLLM downloads the base model into a Docker volume):
  ```
  uv sync                # re-sync after the dependency split
  make up                # wait until healthy (first start can take several minutes)
  curl from /docs at http://localhost:8080/docs
  make parity            # expect >= 90% agreement
  make down
  ```
- If `make up` fails, `make logs` shows which service; VRAM share is `VLLM_GPU_MEMORY_UTILIZATION` (default 0.4).
- State check (2026-12-14): no ZenML run has succeeded yet (two failed runs on 2026-12-11, before the registry-version fix); no `full` adapter trained; Docker images not pulled. MLflow still holds `text2sql-qwen2.5-0.5b-lora` v1-v3 from pre-profile 1k runs (`make reset-mlflow` clears them).
- Registry vs serving gap, seen in real data: `models/smoke/adapter` is smoke v2 (`candidate`) while `production` is v1, so `make up` would serve the candidate. Fix next: serve the `production` alias and report its version in the API.
- Phase 6 (Prometheus / Grafana) dropped by decision. Then phase 8 (CI).

## 2026-12-13

### Progress
- Package reorganized into layers: `core` (sql, prompt, output, guardrails), `config` (params, settings), `data`, `training`, `evaluation` (metrics, report, evaluate), `registry`, `orchestration`, `inference`, `api`. Tests mirror it (`--import-mode=importlib`). No behavior change.
- Phase 5a: FastAPI backend. `POST /v1/generate`; `SQLService` (HTTP-agnostic) over the `SQLGenerator` port with `local` / `vllm` / `fake` backends chosen by `API_INFERENCE_BACKEND`. sqlglot read-only allow-list, input limits, timeout (504), backend errors (503), one error format with request id, JSON logs. No health endpoint (decision).
- New deps: fastapi, uvicorn, pydantic-settings, httpx2, sqlglot (MIT).
- 94 tests pass, lint clean. `make serve` checked with the fake backend; the local backend (GPU) is not run yet.

### Next session
- Run once after pulling this change: `make data` re-runs the DVC stages (module paths changed in `dvc.yaml`); outputs should be byte-identical (same md5 in `dvc.lock`).
- Try `make serve` with the local backend (needs `models/smoke/adapter`) and send a request from `/docs`.
- Phase 5b: install Docker + NVIDIA Container Toolkit, then vLLM + Docker Compose (`make up` / `make down`).

## 2026-12-11

### Progress
- Environment reviewed: RTX 4080 Super 16 GB (driver 620.85), system Python 3.14 (too new for the ML stack, so the project pins 3.12 via uv).
- Missing: uv, Docker, NVIDIA Container Toolkit (Docker is only needed from phase 5).
- Phase 0 files written: PLAN.md, pyproject.toml, Makefile, README (Mermaid diagram + cloud mapping), pre-commit, .gitignore, .env.example, package stub + first test.
- Phase 1 done: Gretel dataset (Apache-2.0, pinned revision), cleaning rules, DVC stage + local remote, reproducibility verified (identical md5 on forced rerun). Kept 1000/1473 train rows and 200/387 test rows.
- Phase 2 prep: LoRA chosen over full fine-tuning (see PLAN.md). torch 2.15 (CUDA 13.2), transformers 5, peft, trl, mlflow installed; GPU + bf16 verified. Qwen2.5-0.5B-Instruct pinned and downloaded to `.cache/`. Chat template + loss mask checked on a real example.
- Phase 2 done: LoRA r=16 (8.8M trainable params), 2 epochs in 36 s, peak VRAM 1.89 GB, train loss 0.36 -> 0.17. Run fully traced in MLflow (`make mlflow`).
- Phase 3 done: `make eval` (~25 s). Execution accuracy base 42.0% -> fine-tuned 52.5%, significant (McNemar p = 0.001). Biggest gains: aggregation, single join. Window functions / multiple joins stay at 0% (genuine model errors, spot-checked).
- Phase 4 done: `make register` (quality gate + `candidate`/`production` aliases, idempotent), auto model card, `make publish` dry-run (credentials only via env vars). First full `make pipeline` run: ~70 s end to end, v1 in production (52.5% execution accuracy).
- Public-repo audit: no secrets; personal data removed from CLAUDE.md (kept only in local assistant memory).
- Data: original files now copied unchanged to `data/raw/` (DVC `download` stage). Basic cleaning added (missing fields, duplicates, train/test contamination): 7 broken train rows and 3 test rows dropped. Test set changed, so `register` now compares against production only when both were evaluated on the same test set.
- Profiles: `smoke` (fast check) and `full` (66,870 / 1,000 / 3,071), fully separate files and registry names. Validation split added; 5% warmup + cosine schedule; validation loss and learning-rate curves in MLflow. Smoke run: 41.5% -> 54.5% execution accuracy, validation loss 0.301 -> 0.247 (no overfitting).
- Orchestration decision: ZenML (Apache-2.0, 0.99) instead of Prefect, for stack portability to Vertex AI / SageMaker Pipelines.
- Phase 7 built (not run end to end yet): ZenML pipeline in `pipeline.py` reusing `train.run`, `evaluate.run`, `register.run`; data step calls DVC. ZenML config kept in `.cache/zenml`, telemetry off. `make pipeline` now runs it; `make zenml` opens the dashboard. A first attempt found a real bug (registry version is an int in MLflow 3), fixed.

### Next session
- First full run (ready, not executed). Commit first so the run is traced to a clean commit, then:
  ```
  make clean-legacy             # old pre-profile outputs
  make reset-mlflow             # old registry versions came from 1k-example runs
  make setup                    # once: initializes ZenML (zenml init)
  make pipeline                 # smoke check via ZenML, ~1.5 min
  make pipeline PROFILE=full    # real run, ~25-30 min
  make publish PROFILE=full     # dry-run of the Hub upload
  make zenml                    # dashboard: runs and steps (Ctrl+C to stop)
  ```
  Then check the validation_loss curve in MLflow (`make mlflow`): still decreasing at the end -> try 2 epochs.
- Phase 5: install Docker + NVIDIA Container Toolkit, then vLLM + FastAPI + guardrails.
