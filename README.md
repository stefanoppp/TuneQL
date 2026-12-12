# TuneQL

An end-to-end **LLM fine-tuning and MLOps pipeline for natural-language-to-SQL**:
versioned data, LoRA training, execution-based evaluation and a model registry, in a
modular, fully local pipeline. Open source, zero cost, built on a single consumer GPU.

> **Status:** walking skeleton with a small model (Qwen2.5-0.5B-Instruct + LoRA).
> Data, training, evaluation, registry and orchestration are in place; serving and
> monitoring are next. See [PLAN.md](PLAN.md) for the roadmap.

## What it does

- **Versioned data:** the original dataset is kept byte-identical in `data/raw/`; cleaning writes a separate derived dataset. Both are versioned with DVC.
- **Fine-tuning:** LoRA supervised fine-tuning (PEFT + TRL) with a validation split, warmup and cosine learning-rate schedule.
- **Traceable runs:** every MLflow run records parameters, loss and learning-rate curves, the git commit, the data version and the prompt version.
- **Fair evaluation:** base model and fine-tuned model answer the same frozen test set; SQL is executed and results compared, with a paired significance test.
- **Model versioning:** a version is registered only if it beats the base model, and promoted to `production` only if it beats the current one.
- **Safe publishing:** Hub upload is a dry run unless explicitly confirmed; credentials come from environment variables only.

## Architecture

```mermaid
flowchart LR
    HFD[(Hugging Face<br/>dataset)] --> DL[download]
    DL --> RAW[(data/raw<br/>original, read-only)]
    RAW --> PREP[clean + split]
    PREP --> PROC[(data/processed<br/>train / validation / test)]

    PROC --> TRAIN[LoRA SFT<br/>PEFT + TRL]
    HFM[(Hugging Face<br/>base model)] --> TRAIN
    TRAIN --> EVAL[evaluate<br/>base vs fine-tuned]
    EVAL --> REG{quality gate}
    REG -->|passes| REGISTRY[(MLflow<br/>Model Registry)]
    REGISTRY --> PUB[publish<br/>dry-run by default] --> HUB[(Hugging Face Hub)]

    TRAIN -. params, curves, lineage .-> MLFLOW[(MLflow<br/>tracking)]
    EVAL -. metrics, report .-> MLFLOW

    REGISTRY -.-> SERVE[vLLM + FastAPI<br/>guardrails]
    SERVE -.-> MON[Prometheus + Grafana]

    classDef planned stroke-dasharray: 5 5
    class SERVE,MON planned
```

- **DVC** versions the data (`download` and `prepare` stages).
- **ZenML** orchestrates `data → train → evaluate → register` and shows each run in its dashboard.
- **MLflow** tracks runs and holds the model registry.
- Dashed boxes are planned (serving and monitoring).

## Quickstart

**Requirements:** Linux, [uv](https://docs.astral.sh/uv/), `make`, git, ~10 GB of disk.
Training and evaluation need an NVIDIA GPU with bf16 support (Ampere or newer); the
small profile peaks at ~2 GB of VRAM. Setup, tests and lint run on any machine.

```bash
git clone <repo-url> tuneql && cd tuneql
make setup                   # Python 3.12 env, git hooks, ZenML init
make test                    # unit tests, no GPU needed
make pipeline                # smoke run: data -> train -> evaluate -> register (~1.5 min)
make pipeline PROFILE=full   # real run (~25-30 min on an RTX 4080 Super)
```

Then explore the results:

```bash
make mlflow   # runs, curves, artifacts, registry -> http://localhost:5000
make zenml    # pipeline runs and steps           -> http://127.0.0.1:8237
```

The first run downloads the dataset (~34 MB) and the base model (~1 GB) into `.cache/`.

## Profiles

The same code runs at two sizes, selected with `PROFILE=` (default `smoke`). Profiles
never share files: data, adapters, reports and registry entries are separate.

| Profile | Train / validation / test | Epochs | Time | Use it for |
|---|---|---|---|---|
| `smoke` | 1,000 / 200 / 200 | 2 | ~1.5 min | Checking that the pipeline works after a change |
| `full` | 66,870 / 1,000 / 3,071 | 1 | ~25-30 min (estimated) | Real runs; only these are published |

## Commands

| Command | What it does |
|---|---|
| `make data` | Copy the original dataset to `data/raw/`, clean it into `data/processed/<profile>/` |
| `make train` | Fine-tune with LoRA, log the run to MLflow |
| `make eval` | Base vs fine-tuned on the test set, report in `reports/<profile>/eval.md` |
| `make register` | Register the adapter if it passes the quality gate |
| `make pipeline` | All of the above, as a ZenML pipeline |
| `make publish` | Dry run of the Hub upload; `PROFILE=full CONFIRM=1` to upload |
| `make test` / `make lint` | Unit tests / style and bug checks |
| `make clean-legacy` / `make reset-mlflow` | Delete old outputs / the local MLflow store |
| `make help` | List every target |

All targets accept `PROFILE=smoke|full`.

## Configuration and secrets

All pipeline parameters live in [`params.yaml`](params.yaml): dataset and model
revisions (pinned commits), profile sizes, LoRA and training hyperparameters.

Credentials are read **only** from environment variables. Copy `.env.example` to
`.env` (gitignored) for local use; in CI they are injected as secrets.

| Variable | Needed for | Purpose |
|---|---|---|
| `HF_TOKEN` | `make publish PROFILE=full CONFIRM=1` | Hugging Face token with write access |
| `HF_REPO_ID` | `make publish` | Target repo, e.g. `user/text2sql-qwen2.5-0.5b-lora` |

## Evaluation

Base model and fine-tuned adapter answer the same held-out test questions, with the
same prompt and greedy decoding; the adapter is the only difference.

- **Execution accuracy** (main metric): the generated SQL and the gold SQL run on the example's SQLite database and their results are compared.
- Also reported: SQL that runs without error, exact match, clean output format.
- **Paired comparison:** how many questions the adapter fixed and broke, with an exact McNemar test.
- Breakdown by query complexity (aggregation, joins, subqueries, window functions…).

**Current results (smoke profile, 200 test questions, ±7 points margin of error):**

| Metric | Base | Fine-tuned |
|---|---|---|
| Execution accuracy | 41.5% | **54.5%** |

The adapter fixed 37 questions and broke 11 (McNemar p = 0.0002). Full report:
[reports/smoke/eval.md](reports/smoke/eval.md). Full-profile results (3,071 test
questions, ±1.8 points) will replace these.

## Model versioning

Every training run that beats the base model becomes a new version of
`text2sql-qwen2.5-0.5b-lora` in the MLflow Model Registry:

- `candidate`: the latest version that passed the quality gate.
- `production`: the best version so far, compared only against versions evaluated on the same test set. Rollback = point it to an older version.

Each Hub release is tagged with its registry version (`v1`, `v2`, …) and ships the
adapter, an auto-generated model card (metrics, hyperparameters, lineage,
limitations, license), the evaluation report and the versioned system prompt.

## Data

[`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
(Apache-2.0), pinned to a commit. Cleaning keeps read-only queries that run on SQLite,
drops broken rows and duplicates, and removes test questions that also appear in the
training split. The [data card](data/README.md) explains every decision.

## Project layout

```
src/text2sql/
  config.py       params.yaml + per-profile file locations
  download.py     original dataset -> data/raw/ (unchanged)
  data.py         cleaning and train / validation / test split
  sql.py          SQLite helpers: statement splitting, read-only check, execution
  prompt.py       chat prompt shared by training and serving
  train.py        LoRA fine-tuning with MLflow logging
  generate.py     batched generation, base model or base + adapter
  evaluate.py     execution accuracy, McNemar test, markdown report
  register.py     registry, quality gate, aliases
  model_card.py   Hugging Face model card from the MLflow run
  publish.py      Hub upload, dry-run by default
  pipeline.py     ZenML pipeline wiring the steps
  tracking.py     lineage tags: git commit, data md5, prompt version
prompts/          versioned prompt templates
data/             data card; raw/ and processed/ tracked by DVC
reports/          evaluation reports per profile
tests/            unit tests (no GPU: models are never loaded)
params.yaml       pipeline parameters
dvc.yaml          data pipeline stages
```

## Tooling and cloud equivalents

| Area | Local tool | AWS | GCP |
|---|---|---|---|
| Data versioning | DVC | S3 versioning / SageMaker Feature Store | GCS / Vertex AI Datasets |
| Training | PEFT + TRL | SageMaker Training Jobs | Vertex AI Custom Training |
| Tracking + registry | MLflow | SageMaker Experiments + Model Registry | Vertex AI Experiments + Model Registry |
| Orchestration | ZenML | SageMaker Pipelines | Vertex AI Pipelines |
| Evaluation | custom, execution-based | SageMaker Clarify / Bedrock evaluation | Vertex AI Gen AI Evaluation |
| Serving *(planned)* | vLLM + FastAPI | SageMaker Endpoints (LMI/vLLM) | Vertex AI Endpoints |
| Guardrails *(planned)* | sqlglot read-only policy | Bedrock Guardrails | Model Armor |
| Monitoring *(planned)* | Prometheus + Grafana | CloudWatch + Model Monitor | Cloud Monitoring + Model Monitoring |
| CI/CD *(planned)* | GitHub Actions | CodePipeline | Cloud Build |
| Model hub | Hugging Face Hub | S3 + Model Registry | Model Garden |

## Roadmap

- [x] Foundations, versioned data, LoRA training, evaluation, registry + Hub publishing
- [x] Orchestration with ZenML *(built; first end-to-end run pending)*
- [ ] Serving: vLLM + FastAPI with SQL guardrails
- [ ] Monitoring: Prometheus + Grafana
- [ ] CI: GitHub Actions
- [ ] Shadow / canary releases between adapter versions
- [ ] Real use case: larger base model (QLoRA), then DPO

## License

Apache-2.0. The base model (Qwen2.5-0.5B-Instruct) and the dataset
(gretelai/synthetic_text_to_sql) are also Apache-2.0.
