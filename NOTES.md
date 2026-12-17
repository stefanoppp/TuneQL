# NOTES

Session log. Newest first; older sessions keep only decisions and measured results.

## 2026-12-17

### Progress
- Splits stratified by `complexity` (scikit-learn `train_test_split`): all rows are cleaned first, then each profile's sizes are drawn keeping the query-type mix. `stats.json` reports rejections, split sizes and complexity mix. The full test set is unchanged, so published scores stay comparable.
- Cleanup: one shared `metrics.paired_outcomes` (was duplicated in report and charts); loss chart title takes the real epoch count; stale pre-profile stage removed from `dvc.lock`.
- Phase 8 (CI) built: `.github/workflows/ci.yml`, one job: install locked deps, compile, run tests. Pre-commit removed. Tests pass without local data, models or MLflow store.
- Docs condensed: README, PLAN.md, NOTES.md.

### Next session
- `make data` and `make data PROFILE=full` (both `prepare` stages are out of date), check `dvc metrics show`; then `make pipeline` to retrain smoke.
- Push and open a pull request: CI must be green (phase 8). Then require the check on `main` (Settings → Branches).
- Serve the registry's `production` version (today `make up` serves the adapter on disk).
- Optional: TRL `packing` and a larger batch (GPU at ~60–90%); evaluate with vLLM instead of `generate`.

## 2026-12-15
- Phase 10: FTI package split, base model only in `params.yaml`, architecture tests.
- Base model → Qwen2.5-Coder-1.5B-Instruct. All 0.5B outputs deleted by decision.
- Coder-1.5B full: 46 min 24 s (train 42 min 15 s, peak 5.19 GB VRAM, eval loss 0.156, eval 4 min 9 s): **65.8%** execution accuracy (base 49.4%; fixed 646, broke 142, p = 1.6e-77). Smoke: 62.5% (base 50.0%).
- 0.5B full, for reference: 17 min 24 s, 40.1% → 61.8% (fixed 809, broke 143).
- Hub: one repo, one branch per profile. 1.5B published as `v1` on `main` after deleting the 0.5B tag; `publish.py` now refuses to reuse a tag.

## 2026-12-13/14 (phase 5)
- 5a: FastAPI `POST /v1/generate`, `SQLService` over the `SQLGenerator` port (`local` / `vllm` / `fake`), sqlglot allow-list, limits, 504/503, JSON logs. No health endpoint (decision).
- 5b: Compose stack (MLflow + vLLM v0.35.0 + API), API image without torch (training stack in the `ml` group). `make up` healthy, API 88 ms, `DELETE` → 422, `make parity` 47/50 = 94%. Images ~38 GB on disk.
- First ZenML smoke run: 58 s. Phase 6 (Prometheus / Grafana) dropped.
- Known gap: `make up` serves the adapter on disk, not the `production` alias.

## 2026-12-11 (phases 0–4, 7)
- Environment: RTX 4080 Super 16 GB, Python pinned to 3.12 via uv (system 3.14 too new).
- Data: Gretel dataset (Apache-2.0, pinned), raw files kept unchanged, DVC stages + local remote, reproducible (identical md5 on rerun).
- Training: LoRA r=16 on Qwen2.5-0.5B, 36 s, 1.89 GB VRAM. Evaluation: 42.0% → 52.5% (p = 0.001); window functions / multiple joins weakest.
- Registry with quality gate and `candidate` / `production`; auto model card; dry-run publish. Production is compared only against runs on the same test set.
- Profiles `smoke` / `full`; validation split, warmup + cosine schedule.
- Orchestration: ZenML chosen over Prefect for stack portability.
