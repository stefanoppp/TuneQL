# TuneQL

An end-to-end **LLM fine-tuning and MLOps pipeline for natural-language-to-SQL**:
versioned data, LoRA training, execution-based evaluation and a model registry, in a
modular, fully local pipeline. Open source, zero cost, built on a single consumer GPU.

> **Status:** walking skeleton with a small model (Qwen2.5-0.5B-Instruct + LoRA).
> Data, training, evaluation, registry, orchestration and serving (FastAPI + vLLM in
> Docker Compose) are in place; CI is next. See [PLAN.md](PLAN.md) for the roadmap.

## What it does

- **Versioned data:** the original dataset is kept byte-identical in `data/raw/`; cleaning writes a separate derived dataset. Both are versioned with DVC.
- **Fine-tuning:** LoRA supervised fine-tuning (PEFT + TRL) with a validation split, warmup and cosine learning-rate schedule.
- **Traceable runs:** every MLflow run records parameters, loss and learning-rate curves, the git commit, the data version and the prompt version.
- **Fair evaluation:** base model and fine-tuned model answer the same frozen test set; SQL is executed and results compared, with a paired significance test.
- **Model versioning:** a version is registered only if it beats the base model, and promoted to `production` only if it beats the current one.
- **Safe publishing:** Hub upload is a dry run unless explicitly confirmed; credentials come from environment variables only.
- **GPU serving:** `make up` starts vLLM (base model + LoRA adapter), the API and MLflow with Docker Compose; the API image has no torch.
- **Guarded API:** FastAPI backend that returns only single, read-only SQL queries (sqlglot allow-list), with input limits, timeouts, a stable error format and JSON logs.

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

    TRAIN --> ADAPTER[(LoRA adapter)]
    subgraph STACK [Docker Compose: make up]
        API[FastAPI<br/>guardrails] --> VLLM[vLLM<br/>base + LoRA, GPU]
        MLUI[MLflow server]
    end
    ADAPTER --> VLLM
    MLFLOW --- MLUI
    API -. dev, no Docker .-> LOCAL[local backend<br/>transformers]
```

- **DVC** versions the data (`download` and `prepare` stages).
- **ZenML** orchestrates `data → train → evaluate → register` and shows each run in its dashboard.
- **MLflow** tracks runs and holds the model registry.
- **vLLM** serves the base model with the LoRA adapter on the GPU (OpenAI-compatible API).
- **FastAPI** applies the guardrails and calls the model through a swappable inference backend.
- **Logs** are structured JSON (request id, status, latency, error codes; never user content).

## Quickstart

**Requirements:** Linux, [uv](https://docs.astral.sh/uv/), `make`, git, ~10 GB of disk
(plus ~10 GB for the Docker images used by `make up`).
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

Serve the trained adapter (needs Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)):

```bash
make up       # MLflow :5000, vLLM :8000, API :8080 (first start pulls ~10 GB of images)
make parity   # vLLM and the local backend give the same SQL on test questions
make down
```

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
| `make serve` | Run the API without Docker at http://localhost:8080/docs |
| `make up` / `make down` | Start / stop MLflow, vLLM and the API with Docker Compose |
| `make logs` | Follow the logs of the running stack |
| `make parity` | Compare vLLM and local-backend answers on test data (stack running) |
| `make test` / `make lint` | Unit tests / style and bug checks |
| `make reset-mlflow` | Delete the local MLflow store (all runs and registry versions) |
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

## API

```bash
make up                                   # Docker: API -> vLLM (base model + smoke adapter)
make serve                                # no Docker: loads models/smoke/adapter in-process
API_INFERENCE_BACKEND=fake make serve     # no model, canned answer: try the API anywhere
```

```bash
curl -s localhost:8080/v1/generate -H 'content-type: application/json' -d '{
  "question": "How many employees work in each department?",
  "schema": "CREATE TABLE employees (id INT, name TEXT, department TEXT);"
}'
```

Example response (values are illustrative). `model` says which model answered: with
the local backend, the registered model name and training run; behind vLLM
(`make up`), the LoRA adapter name vLLM serves (`text2sql`).

```json
{"sql": "SELECT department, COUNT(*) FROM employees GROUP BY department;",
 "model": "text2sql-qwen2.5-0.5b-lora-smoke@run:1a2b3c4d", "prompt_version": "v1",
 "latency_ms": 180.4, "usage": {"prompt_tokens": 61, "completion_tokens": 14}}
```

Interactive docs (OpenAPI) at `/docs`. Every response carries an `X-Request-ID` header.

**Guardrails.** The question and schema must be non-empty and below a length limit,
generation is capped in tokens and time, and the answer must parse (sqlglot, SQLite
dialect) as **one read-only query**. Everything else is rejected, including DML hidden
behind a CTE, `PRAGMA` and `ATTACH`. Unsafe SQL is never returned.

**Errors** share one format, `{"error": {"code", "message", "request_id"}}`:

| Status | Codes | When |
|---|---|---|
| 422 | `invalid_request`, `empty_question`, `empty_schema`, `question_too_long`, `schema_too_long` | Bad input |
| 422 | `not_read_only`, `multiple_statements`, `invalid_sql` | The model answer broke the SQL policy |
| 503 | `model_unavailable` | Backend failed or unreachable |
| 504 | `timeout` | No answer within `API_REQUEST_TIMEOUT_S` |
| 500 | `internal_error` | Unexpected bug (logged with its traceback, details hidden) |

**Configuration** comes from `API_*` environment variables (see `.env.example`):
backend (`local`, `vllm`, `fake`), adapter, vLLM URL, limits and timeout. `make serve`
reads them from `.env`; with `make up`, `compose.yaml` configures the API container
itself (backend `vllm`, pointing at the `vllm` service). vLLM's GPU share defaults to
40% of VRAM: change it with `VLLM_GPU_MEMORY_UTILIZATION=0.5 make up`.

**Design.** Layers depend inwards only: routes → service → core (prompt, guardrails)
and the inference *port*. Backends are adapters behind that port: vLLM is one of them,
and serving from a SageMaker or Vertex AI endpoint would add one more class, not
change the API.

```mermaid
flowchart LR
    R[routes<br/>HTTP only] --> S[SQLService<br/>use case]
    S --> C[core<br/>prompt, output parsing, guardrails]
    S --> P[[SQLGenerator port]]
    P --- L[LocalGenerator]
    P --- V[VLLMGenerator]
    P --- F[FakeGenerator<br/>tests]
```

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
  core/            pure domain logic, no ML or web dependencies
    sql.py           SQLite helpers: statement splitting, execution
    prompt.py        chat prompt shared by training, evaluation and serving
    output.py        extract the SQL from a model answer
    guardrails.py    input limits + read-only SQL policy (sqlglot)
  config/
    params.py        params.yaml + per-profile file locations
    settings.py      API settings from API_* environment variables
  data/            download (original files -> data/raw/), prepare (clean + split)
  training/        LoRA fine-tuning with MLflow logging
  evaluation/      metrics (scoring, McNemar), report (markdown), evaluate (entry point),
                   parity (local vs vLLM answers)
  registry/        register (quality gate, aliases), model_card, publish (Hub)
  orchestration/   ZenML pipeline wiring the steps
  inference/       SQLGenerator port + backends: local, vllm, fake; factory
  api/             FastAPI: app factory, routes, schemas, service, errors, middleware, logs
  tracking.py      lineage: git commit, data md5, prompt version, adapter -> run id
prompts/           versioned prompt templates
data/              data card; raw/ and processed/ tracked by DVC
reports/           evaluation reports per profile
tests/             mirrors src/; no GPU needed (models are mocked)
docker/            API image (multi-stage, uv, no torch)
compose.yaml       serving stack: MLflow + vLLM + API
params.yaml        pipeline parameters
dvc.yaml           data pipeline stages
```

## Tooling and cloud equivalents

| Area | Local tool | AWS | GCP |
|---|---|---|---|
| Data versioning | DVC | S3 versioning / SageMaker Feature Store | GCS / Vertex AI Datasets |
| Training | PEFT + TRL | SageMaker Training Jobs | Vertex AI Custom Training |
| Tracking + registry | MLflow | SageMaker Experiments + Model Registry | Vertex AI Experiments + Model Registry |
| Orchestration | ZenML | SageMaker Pipelines | Vertex AI Pipelines |
| Evaluation | custom, execution-based | SageMaker Clarify / Bedrock evaluation | Vertex AI Gen AI Evaluation |
| Serving | vLLM + FastAPI, Docker Compose | SageMaker Endpoints (LMI/vLLM) | Vertex AI Endpoints (vLLM container) |
| Guardrails | sqlglot read-only policy, input limits | Bedrock Guardrails | Model Armor |
| Logging | structured JSON logs | CloudWatch Logs | Cloud Logging |
| CI/CD *(planned)* | GitHub Actions | CodePipeline | Cloud Build |
| Model hub | Hugging Face Hub | S3 + Model Registry | Model Garden |

## Roadmap

- [x] Foundations, versioned data, LoRA training, evaluation, registry + Hub publishing
- [x] Orchestration with ZenML *(built; first end-to-end run pending)*
- [x] Serving API: FastAPI with SQL guardrails and swappable inference backends
- [x] Serving: vLLM in Docker Compose (`make up`) *(built; first run pending)*
- [ ] CI: GitHub Actions
- [ ] Shadow / canary releases between adapter versions
- [ ] Real use case: larger base model (QLoRA), then DPO

## License

Apache-2.0. The base model (Qwen2.5-0.5B-Instruct) and the dataset
(gretelai/synthetic_text_to_sql) are also Apache-2.0.
