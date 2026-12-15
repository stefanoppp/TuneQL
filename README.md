<p align="center">
  <img src="docs/assets/tuneql-logo.webp" alt="TuneQL" width="240">
</p>

<p align="center">
  <b>Fine-tune, evaluate and serve an open-source LLM that turns questions into SQL.</b><br>
  End-to-end MLOps on a single consumer GPU. Fully local, zero cost.
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="PEFT + TRL" src="https://img.shields.io/badge/training-PEFT%20%2B%20TRL-orange">
  <img alt="MLflow" src="https://img.shields.io/badge/tracking-MLflow-0194E2">
  <img alt="vLLM" src="https://img.shields.io/badge/serving-vLLM-7B61FF">
  <img alt="ZenML" src="https://img.shields.io/badge/orchestration-ZenML-431D93">
</p>

---

**Contents:** [What is TuneQL](#what-is-tuneql) · [How it works](#how-it-works) ·
[Quickstart](#quickstart) · [Repository layout](#repository-layout) · [Changing the base model](#changing-the-base-model) ·
[Commands](#commands) · [Profiles](#profiles) · [Configuration](#configuration-and-secrets) ·
[API](#api) · [Results](#results) · [Evaluation](#evaluation) · [Model versioning](#model-versioning) ·
[Data](#data) · [Cloud equivalents](#tooling-and-cloud-equivalents) · [Roadmap](#roadmap)

## What is TuneQL

TuneQL is a **text-to-SQL** model trained and run by a complete, reproducible MLOps
pipeline. You give it a question in plain English and a database schema, and it
answers with **one safe, read-only SQL query**. Every step that produces the model
is versioned, measured and repeatable: data preparation, LoRA fine-tuning,
evaluation against the base model, registration and GPU serving.

- **Versioned data:** the original dataset stays byte-identical; cleaning writes a separate derived dataset. Both are tracked with DVC.
- **Model-agnostic:** the base model is three lines of `params.yaml`; registry names, model card and serving derive from them.
- **FTI architecture:** feature, training and inference pipelines in separate packages that share storage, never code.
- **LoRA fine-tuning:** PEFT + TRL, with a validation split, warmup and cosine schedule.
- **Traceable runs:** every MLflow run records params, curves, git commit, data version and prompt version.
- **Fair evaluation:** base and fine-tuned models answer the same frozen test set; SQL is *executed* and results compared, with a paired significance test.
- **Quality gate:** a model is registered only if it beats the base model, and promoted only if it beats production.
- **Guarded serving:** FastAPI in front of vLLM; only single, read-only queries leave the API.
- **Cloud-ready design:** every local tool maps to a SageMaker / Vertex AI equivalent.

> **Status:** base model **Qwen2.5-Coder-1.5B-Instruct** + LoRA reaches **65.8%**
> execution accuracy (base: 49.4%) and is published on the Hugging Face Hub. Data,
> training, evaluation, registry, orchestration and serving (FastAPI + vLLM in Docker
> Compose) are done and validated. CI is next. See [Results](#results) and [PLAN.md](PLAN.md).

## How it works

The code follows the **FTI** pattern: three independent pipelines that only talk
through shared storage, never through code.

| Pipeline | Does | Reads | Writes |
|---|---|---|---|
| **Feature** | Download, clean and split the data | Hugging Face dataset | `data/processed/` (versioned with DVC) |
| **Training** | Fine-tune, evaluate, apply the quality gate | `data/processed/` + base model | Adapter in the MLflow Model Registry |
| **Inference** | Serve guarded SQL answers, publish releases | Model Registry / adapter | API responses, Hugging Face Hub |

Step by step, each stage is a `make` target that writes its output to a known place:

| # | Stage | Command | Output |
|---|---|---|---|
| 1 | **Data:** download the original dataset, clean it, split it | `make data` | `data/raw/` (untouched), `data/processed/<profile>/` |
| 2 | **Train:** LoRA fine-tune of the base model | `make train` | `models/<profile>/adapter/` + MLflow run |
| 3 | **Evaluate:** base vs fine-tuned on the same test set | `make eval` | `reports/<profile>/eval.md` + MLflow metrics |
| 4 | **Register:** quality gate, then MLflow Model Registry | `make register` | registry version with `candidate` / `production` alias |
| 5 | **Serve:** vLLM (base + adapter) behind a guarded API | `make up` | API on `:8080`, vLLM on `:8000`, MLflow on `:5000` |

`make pipeline` runs stages 1–4 with ZenML: the feature pipeline, then the training pipeline.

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

What each tool does:

- **DVC** versions the data (`download` and `prepare` stages in [`dvc.yaml`](dvc.yaml)).
- **PEFT + TRL** train a small LoRA adapter on top of the frozen base model.
- **MLflow** tracks every run and holds the model registry.
- **ZenML** orchestrates the feature pipeline and the training pipeline (`train → evaluate → register`) and shows each run in its dashboard.
- **vLLM** serves the base model with the LoRA adapter on the GPU (OpenAI-compatible API).
- **FastAPI** applies the guardrails and calls the model through a swappable inference backend.
- **Logs** are structured JSON (request id, status, latency, error codes; never user content).

## Quickstart

**Requirements**

- Linux, [uv](https://docs.astral.sh/uv/), `make`, git, ~10 GB of free disk.
- For training and evaluation: an NVIDIA GPU with bf16 support (Ampere or newer). With the 1.5B model, training peaks at ~5.2 GB of VRAM.
- For serving with `make up`: Docker, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) and ~40 GB more disk for the images (vLLM alone is ~36 GB).
- Setup, tests and lint run on any machine, no GPU needed.

**1. Install and test**

```bash
git clone <repo-url> tuneql && cd tuneql
make setup     # Python 3.12 env with uv, git hooks, ZenML init
make test      # unit tests, models are mocked
```

**2. Run the pipeline**

```bash
make pipeline                # smoke run: data -> train -> evaluate -> register (~3 min)
make pipeline PROFILE=full   # real run (~46 min on an RTX 4080 Super)
```

The first run downloads the dataset (~34 MB) and the base model (~3 GB) into `.cache/`.

**3. Explore the results**

```bash
make mlflow    # runs, curves, artifacts, registry -> http://localhost:5000
make zenml     # pipeline runs and steps           -> http://127.0.0.1:8237
```

The evaluation report is written to `reports/<profile>/eval.md`.

**4. Serve the model**

```bash
make up        # MLflow :5000, vLLM :8000, API :8080 (first start pulls the images)
make parity    # check vLLM and the local backend return the same SQL
make down      # stop the stack
```

Open http://localhost:8080/docs to try the API, or see [API](#api) for a `curl` example.
No GPU? `API_INFERENCE_BACKEND=fake make serve` runs the API with a canned answer.

## Repository layout

```
tuneql/
├── Makefile               # entry point: every workflow is a make target
├── params.yaml            # pipeline parameters: dataset, model, profiles, LoRA hyperparameters
├── dvc.yaml, dvc.lock     # data pipeline stages and their pinned outputs
├── compose.yaml           # serving stack: MLflow + vLLM + API
├── pyproject.toml, uv.lock
├── .env.example           # environment variable names (copy to .env, never commit it)
│
├── src/text2sql/          # all the code
│   │
│   │   # --- shared by every pipeline ---
│   ├── core/              # pure domain logic, no ML or web dependencies
│   │   ├── sql.py         #   SQLite helpers: statement splitting, execution
│   │   ├── prompt.py      #   chat prompt shared by training, evaluation and serving
│   │   ├── output.py      #   extract and normalize the SQL from a model answer
│   │   └── guardrails.py  #   input limits + read-only SQL policy (sqlglot)
│   ├── config/            # params.yaml loader, registry naming, API settings (API_* env vars)
│   ├── modeling.py        # the only place that loads a base model (driven by params.yaml)
│   ├── tracking.py        # lineage: git commit, data md5, prompt version
│   │
│   │   # --- the three FTI pipelines (never import each other) ---
│   ├── feature_pipeline/  # download (original -> data/raw), prepare (clean + split)
│   ├── training_pipeline/ # train (LoRA), evaluate + metrics + report + charts, register + model card
│   ├── inference_pipeline/
│   │   ├── api/           #   FastAPI: routes, schemas, service, errors, middleware, logs
│   │   ├── generators/    #   SQLGenerator port + backends: local, vllm, fake
│   │   ├── parity.py      #   vLLM vs local backend check
│   │   ├── publish.py     #   Hugging Face Hub release (dry-run by default)
│   │   └── space.py       #   builds + publishes the Gradio demo Space (dry-run by default)
│   │
│   └── orchestration/     # ZenML: feature pipeline + training pipeline
│
├── tests/                 # mirrors src/; runs without a GPU
├── space/                 # Gradio demo app for the Hugging Face Space (see `make space`)
├── prompts/               # versioned system prompts (text2sql_v1.yaml)
├── docker/                # API image (multi-stage, uv, no torch)
├── docs/assets/           # logo; results/ holds the charts drawn by `make charts`
│
├── data/                  # data card (README.md); contents tracked by DVC
│   ├── raw/               #   original dataset, byte-identical; never edit by hand
│   └── processed/<profile>/   # cleaned train / validation / test splits + stats
├── models/<profile>/      # generated: trained LoRA adapter
├── reports/<profile>/     # generated: evaluation report and predictions
├── mlflow.db, mlruns/     # generated: local MLflow store (runs, artifacts, registry)
│
├── PLAN.md                # phases with acceptance criteria and status
└── NOTES.md               # session log: progress and next steps
```

Dependency rules, enforced by `tests/test_architecture.py`:

- The three pipelines never import each other; they share only `core/`, `config/`, `modeling.py` and `tracking.py`.
- Shared modules never import a pipeline.
- No base model name appears in `src/`: it lives only in `params.yaml`.

Training, evaluation and serving all build prompts with the same `core/prompt.py`,
so the model sees the same format everywhere.

## Changing the base model

1. Pick a model and **check its license** on its Hugging Face page (Apache-2.0 or MIT preferred).
2. Edit the `model` section of [`params.yaml`](params.yaml):
   ```yaml
   model:
     name: Org/Some-Model-Instruct      # Hugging Face id
     revision: <40-char commit hash>    # pinned: an adapter only works on its exact base
     license: apache-2.0                # goes into the model card
     dtype: bfloat16
   ```
3. Run `make pipeline` (smoke) to check it, then `make pipeline PROFILE=full`.

Everything else follows: the registry entry is named after the model
(`text2sql-<model-slug>-lora`), the model card takes its name and license, and
`make up` serves it with vLLM. The processed data is model-independent, so every
model is trained and tested on the same examples. Models larger than ~3B need QLoRA
to fit 16 GB, which is not implemented yet.

## Commands

| Command | What it does |
|---|---|
| `make setup` | Create the virtual env, install git hooks, initialize ZenML |
| `make data` | Copy the original dataset to `data/raw/`, clean it into `data/processed/<profile>/` |
| `make train` | Fine-tune with LoRA, log the run to MLflow |
| `make eval` | Base vs fine-tuned on the test set, report in `reports/<profile>/eval.md` |
| `make charts` | Draw the README result charts into `docs/assets/results/` (`PROFILE=full`) |
| `make register` | Register the adapter if it passes the quality gate |
| `make pipeline` | Feature pipeline, then training pipeline (train → eval → register), with ZenML |
| `make publish` | Dry run of the Hub upload; `CONFIRM=1` to upload (one branch per profile) |
| `make space` | Dry run of the demo Space build; `CONFIRM=1` to upload, `ADAPTER_REVISION=vN` to pin |
| `make mlflow` / `make zenml` | Open the MLflow UI / ZenML dashboard without Docker |
| `make serve` | Run the API without Docker at http://localhost:8080/docs |
| `make up` / `make down` | Start / stop MLflow, vLLM and the API with Docker Compose |
| `make logs` | Follow the logs of the running stack |
| `make parity` | Compare vLLM and local-backend answers on test data (stack running) |
| `make test` / `make lint` / `make format` | Unit tests / style and bug checks / auto-fix style |
| `make reset-mlflow` | Delete the local MLflow store (all runs and registry versions) |
| `make help` | List every target |

All targets accept `PROFILE=smoke|full`.

## Profiles

The same code runs at two sizes, selected with `PROFILE=` (default `smoke`). Profiles
never share files: data, adapters, reports and registry entries are separate.

| Profile | Train / validation / test | Epochs | Time | Use it for |
|---|---|---|---|---|
| `smoke` | 1,000 / 200 / 200 | 2 | ~3 min | Checking that the pipeline works after a change |
| `full` | 66,870 / 1,000 / 3,071 | 1 | ~46 min | Real runs; published to the Hub's `main` branch |

## Configuration and secrets

All pipeline parameters live in [`params.yaml`](params.yaml): dataset and base model
(name, pinned revision, license), profile sizes, LoRA and training hyperparameters.

Credentials are read **only** from environment variables. Copy `.env.example` to
`.env` (gitignored) for local use; in CI they are injected as secrets.

| Variable | Needed for | Purpose |
|---|---|---|
| `HF_TOKEN` | `make publish CONFIRM=1` | Hugging Face token with write access |
| `HF_REPO_ID` | `make publish` | Target repo, e.g. `your-username/TuneQL` (created on first publish) |
| `HF_SPACE_ID` | `make space CONFIRM=1` | Demo Space (optional, defaults to `HF_REPO_ID`; create it on the Hub first, Gradio SDK) |
| `API_*` | `make serve` | Backend, adapter, vLLM URL, limits and timeout (see `.env.example`) |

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
 "model": "text2sql-qwen2.5-coder-1.5b-instruct-lora-smoke@run:1a2b3c4d", "prompt_version": "v1",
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

**Configuration.** `make serve` reads `API_*` variables from `.env`; with `make up`,
`compose.yaml` configures the API container itself (backend `vllm`, pointing at the
`vllm` service). vLLM's GPU share defaults to 40% of VRAM: change it with
`VLLM_GPU_MEMORY_UTILIZATION=0.5 make up`.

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

## Results

Qwen2.5-Coder-1.5B-Instruct + LoRA (registry v1, `production`), `full` profile:
3,071 held-out test questions, greedy decoding, same prompt for both models. Margin of
error ±1.8 points. Charts are drawn from `reports/full/predictions.jsonl` and the
MLflow run by `make charts PROFILE=full`; source numbers in
[reports/full/eval.md](reports/full/eval.md).

![Base vs fine-tuned: execution accuracy 49.4% to 65.8%, SQL that runs 89.5% to 99.0%, exact match 26.0% to 36.3%](docs/assets/results/overall.png)

Fine-tuning fixed 646 questions and broke 142: the gain is not noise (exact McNemar
test, p = 1.6e-77).

![Per-question change: 1,376 correct before and after, 646 fixed, 142 broken, 907 wrong before and after](docs/assets/results/paired.png)

Every complexity class improves, most on aggregations and joins. Window functions and
subqueries remain the weak spot.

![Execution accuracy by query complexity, base vs fine-tuned](docs/assets/results/complexity.png)

One epoch over 66,870 examples; validation loss tracks training loss to the end
(0.156 vs 0.157), so there is no sign of overfitting.

![Train and validation loss during fine-tuning](docs/assets/results/loss.png)

### Benchmarks

**Base model comparison** (same data, prompt, LoRA settings and test set; one RTX 4080 Super, 16 GB):

| Base model | Base accuracy | Fine-tuned | Gain | Training time | Peak VRAM |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 40.1% | 61.8% | +21.7 | 14 min 17 s | 2.13 GB |
| **Qwen2.5-Coder-1.5B-Instruct** (current) | 49.4% | **65.8%** | +16.4 | 42 min 15 s | 5.19 GB |

The code model starts 9 points higher and ends 4 points higher, for 3× the training
time; both fit comfortably in 16 GB. Only the 1.5B outputs are kept in the repo; the
0.5B numbers come from its recorded run.

**Run cost** (Coder-1.5B, `full` profile):

| Step | Measure |
|---|---|
| Trainable parameters | 18.5 M (LoRA r=16, alpha=32) |
| Adapter size | 85 MB (the 1.5B base model is ~3 GB) |
| Training | 42 min 15 s, 1 epoch, batch 16, peak VRAM 5.19 GB |
| Evaluation | 4 min 9 s for 2 × 3,071 generations (base + fine-tuned) |
| Full pipeline | 46 min 24 s end to end |

**Serving** (measured with `make up` on the earlier 0.5B adapter; not yet re-run for the 1.5B):

| Check | Result |
|---|---|
| vLLM vs local `transformers` parity | 47/50 identical SQL (94%, threshold 90%) |
| API round trip, one request | 88 ms |
| Write query (`DELETE`) | rejected with 422 `not_read_only` |

## Evaluation

Base model and fine-tuned adapter answer the same held-out test questions, with the
same prompt and greedy decoding; the adapter is the only difference.

- **Execution accuracy** (main metric): the generated SQL and the gold SQL run on the example's SQLite database and their results are compared.
- Also reported: SQL that runs without error, exact match, clean output format.
- **Paired comparison:** how many questions the adapter fixed and broke, with an exact McNemar test.
- Breakdown by query complexity (aggregation, joins, subqueries, window functions…).

Current numbers, charts and benchmarks: [Results](#results).

## Model versioning

Every training run that beats the base model becomes a new version of
`text2sql-<model-slug>-lora` in the MLflow Model Registry (one entry per base model,
plus a `-smoke` entry for smoke runs):

- `candidate`: the latest version that passed the quality gate.
- `production`: the best version so far, compared only against versions evaluated on the same test set. Rollback = point it to an older version.

`make publish` uploads the `production` version to a single Hugging Face model repo
(`HF_REPO_ID`), one branch per profile so they never mix:

| Profile | Hub branch | Tags | Download with |
|---|---|---|---|
| `full` | `main` (the default download) | `v1`, `v2`, … | `revision="v1"` |
| `smoke` | `smoke` | `smoke-v1`, `smoke-v2`, … | `revision="smoke-v1"` |

Each release ships the adapter, an auto-generated model card (metrics,
hyperparameters, lineage, limitations, license; smoke builds carry a warning), the
evaluation report and the versioned system prompt. The branch holds exactly the
files of its latest release; older releases stay reachable through their tags.
Publishing is a dry run unless `CONFIRM=1` is given:

```bash
make publish PROFILE=full               # show what would be uploaded, upload nothing
make publish PROFILE=full CONFIRM=1     # upload to branch main, tag vN
```

### Demo Space

A Gradio Hugging Face Space (`HF_SPACE_ID`, defaults to `HF_REPO_ID`) serves the
latest `vN` release of the adapter: question + schema + optional sample rows in, SQL and
its result on an in-memory SQLite database out. It reuses the package's prompt, guardrails
and generation code (`text2sql.core`, `text2sql.modeling`), so it answers like the API;
it also accepts only `CREATE` / `INSERT ... VALUES` in the visitor's setup script.

The Space code is generic and configured only through `DEMO_*` environment variables
(Space settings → *Variables*), so a duplicated Space can serve any adapter without code
changes:

| Variable | Default | Purpose |
|---|---|---|
| `DEMO_ADAPTER_REPO` | *(required)* | Hub repo with the LoRA adapter and its prompt file |
| `DEMO_ADAPTER_REVISION` | `main` | Adapter release to serve (`v1`, `v2`, ...) |
| `DEMO_BASE_MODEL` | from `adapter_config.json` | Base model the adapter is merged into |
| `DEMO_BASE_MODEL_REVISION` | latest | Base model commit the adapter was trained on |
| `DEMO_MAX_QUESTION_CHARS` / `DEMO_MAX_SCHEMA_CHARS` / `DEMO_MAX_NEW_TOKENS` | `500` / `8000` / `256` | Guardrail limits, as in the API |

`make space` uploads `space/` plus that shared code, and sets the variables from
`params.yaml` (pinned base model) and the API settings; `CONFIRM=1` to upload.

## Data

[`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
(Apache-2.0), pinned to a commit. Cleaning keeps read-only queries that run on SQLite,
drops broken rows and duplicates, and removes test questions that also appear in the
training split. The [data card](data/README.md) explains every decision.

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
| Public demo | Gradio on Hugging Face Spaces | SageMaker Studio / Endpoint + app | Vertex AI Endpoint + Cloud Run |

## Roadmap

- [x] Foundations, versioned data, LoRA training, evaluation, registry + Hub publishing
- [x] Serving API: FastAPI with SQL guardrails and swappable inference backends
- [x] Serving: vLLM in Docker Compose (`make up`, parity check 94%)
- [x] Orchestration with ZenML (both profiles run end to end)
- [x] Model-agnostic FTI layout; base model swapped to Qwen2.5-Coder-1.5B-Instruct (65.8%, published)
- [x] Public Gradio demo on Hugging Face Spaces (`make space`, free ZeroGPU)
- [ ] Serve the registry's `production` version (today `make up` serves the latest adapter on disk)
- [ ] CI: GitHub Actions
- [ ] Shadow / canary releases between adapter versions
- [ ] Real use case: larger base model (QLoRA), then DPO

## License

Apache-2.0. The base model (Qwen2.5-Coder-1.5B-Instruct) and the dataset
(gretelai/synthetic_text_to_sql) are also Apache-2.0.
