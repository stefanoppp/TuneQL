# NOTES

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
