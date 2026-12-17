# CLAUDE.md — TuneQL

Portfolio project: a local, open-source **MLOps walking skeleton** (end-to-end infra with a tiny model), later plugged into the real use case: **fine-tuning an LLM for text-to-SQL** (SFT with LoRA/QLoRA, then DPO).

The repo is public: it must look professional, reproducible, production-like, but small. Never add personal data about the owner.

## Language
- **Talk to the user in Spanish** (rioplatense is fine). Be **concise and professional**: answer first, short bullets, offer more detail instead of writing it.
- **Everything in the repo is English, no exceptions**: code, identifiers, comments, docs, README, NOTES.md, PLAN.md, model cards, commit messages. Only the conversation with the user is in Spanish.

## Hard rules (ask first, always)
Ask for explicit confirmation before:
- Installing system packages (pacman/yay, drivers, toolkit). If something is missing: say what to install and wait.
- Creating anything outside this directory.
- Publishing to Hugging Face Hub or GitHub (push, repo creation, uploads).
- Running destructive commands (rm -rf, git reset --hard, docker volume prune, dvc gc, etc.).

Also:
- **Never modify the original dataset.** Any change is written as a separate derived dataset (e.g. `data/processed/`).
- **Never commit secrets.** `HF_TOKEN` etc. live in env vars / `.env` (gitignored). `.env.example` contains names only.
- **Check the license** of every model and dataset before using it; prefer **Apache 2.0**. Record license in the model card.
- **Zero budget**: open source + local only. Cloud comes at the end, using free credits, for a partial port.
- If something doesn't fit in 16 GB VRAM or takes too long: report it **with numbers** (VRAM, time, tokens) and propose the smallest alternative. Never shrink scope silently.

## Environment
- Arch-based Linux, single NVIDIA GPU with **16 GB** VRAM (RTX 4080 Super).
- Don't assume: verify `nvidia-smi`, Docker, NVIDIA Container Toolkit, Python and `uv` versions before relying on them.

## Workflow
1. Before writing code for a new stage: review env, propose structure + PLAN.md (phases with **measurable acceptance criteria**), wait for approval.
2. Short phases; each ends with something runnable and demoable. **Never run git: the user handles versioning.** At the end of each phase: give a short summary (what works / what failed / what's next) and **wait for OK**.
3. Tests for everything except training itself (mock the model; CI has no GPU).
4. README kept up to date from the first commit, with an architecture diagram (Mermaid).
5. At the end of each working session, leave the repo in a running state and update `NOTES.md` with two short sections: **"Progress"** and **"Next session"**.
6. When choosing a tool, state its **SageMaker / Vertex AI equivalent** (cloud portability). Keep the mapping table in README.

## Target stack (proposal, open to discussion)
| Area | Tool | AWS SageMaker / Bedrock | GCP Vertex AI |
|---|---|---|---|
| Project mgmt | uv, pyproject.toml, ruff, pytest, Makefile (no pre-commit: checks run in CI) | — | — |
| Data versioning | DVC (local remote) + toy dataset | SageMaker Feature Store / S3 versioning | Vertex AI Datasets / GCS |
| Training | PEFT (LoRA/QLoRA) + TRL (SFTTrainer → DPOTrainer later) | SageMaker Training Jobs / JumpStart fine-tuning, Bedrock custom models | Vertex AI Custom Training / tuning |
| Tracking + registry | MLflow (docker compose) | SageMaker Experiments + Model Registry | Vertex AI Experiments + Model Registry |
| Evaluation | Reproducible script, fixed test set, baseline comparison, markdown report + MLflow | SageMaker Clarify / Bedrock model evaluation | Vertex AI Gen AI Evaluation |
| Guardrails | Output validation + length limits in API, extension point for Llama Guard / NeMo Guardrails (SQL read-only policy via sqlglot in text-to-SQL stage) | Bedrock Guardrails | Vertex AI safety filters / Model Armor |
| Serving | vLLM (GPU, Docker) + FastAPI (guardrails, timeouts, error handling; no health endpoint by decision) | SageMaker Endpoints (LMI/vLLM) | Vertex AI Endpoints (vLLM) |
| Observability | structured JSON logs only (Prometheus / Grafana dropped by decision) | CloudWatch + SageMaker Model Monitor | Cloud Monitoring + Vertex Model Monitoring |
| Orchestration | ZenML (chosen for stack portability to Vertex/SageMaker; see PLAN.md phase 7) | SageMaker Pipelines | Vertex AI Pipelines |
| CI/CD | GitHub Actions: install locked deps, compile, tests (mocked model) | SageMaker Projects / CodePipeline | Cloud Build |
| Artifacts hub | Hugging Face Hub: adapter + model with version tags, auto model card, versioned system prompt file | S3 + Model Registry | GCS + Model Registry / Model Garden |

Every MLflow run logs: params, metrics, **git commit hash**, **data version (DVC)**, **prompt version**.

Hugging Face publishing script: **dry-run by default**; publishes only with an explicit confirmation flag. Model card auto-generated (dataset, hyperparams, metrics, limitations, license).

Keep the data design open to a future **rioplatense Spanish dataset** contribution to **SomosNLP**.

Base model: set only in `params.yaml` (`model:` section); currently Qwen2.5-Coder-1.5B-Instruct (Apache-2.0, verified). The skeleton was validated with Qwen2.5-0.5B-Instruct. Code follows the FTI split (`feature_pipeline`, `training_pipeline`, `inference_pipeline`), enforced by `tests/test_architecture.py`.

## Makefile targets (contract)
`make setup`, `make data`, `make train`, `make eval`, `make serve`, `make test`, `make up`, `make down`, `make pipeline`.

## Definition of done — skeleton stage
- `make up` starts MLflow, vLLM and the API.
- `make pipeline` runs data → training → evaluation → model registration for the tiny model.
- The API answers with guardrails applied and structured JSON logs.

## Current status
Stage: **phase 5 done** (5b validated: `make up` healthy, `make parity` 94%). Phase 7 (ZenML): smoke and full runs succeeded with the 0.5B model (61.8% execution accuracy). Phase 6 (observability) dropped. Phase 10 done (model-agnostic FTI; Coder-1.5B full: 65.8% execution accuracy, published to the Hub as v1). Phase 8 (CI) built: `.github/workflows/ci.yml`, pre-commit removed; pending a green run on GitHub. Next: serve the registry's `production` version. Update this line as phases complete (details go in PLAN.md / NOTES.md).

## Helpers
- `.claude/agents/llm-expert.md`: LLM fine-tuning/serving expert subagent (only spawn when the user asks for it).
