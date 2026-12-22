<p align="center">
  <img src="docs/assets/tuneql-logo.webp" alt="TuneQL" width="240">
</p>

<p align="center">
  <b>Fine-tune, evaluate and serve an open-weight LLM that turns questions into SQL.</b><br>
  End-to-end MLOps on a single consumer GPU. Fully local, zero cost.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/stefanoppp/TuneQL"><b>🤗 Try the demo on Hugging Face Spaces</b></a> ·
  <a href="https://huggingface.co/stefanoppp/TuneQL"><b>Model weights</b></a><br>
  <sub>The demo may take a few minutes to wake up. It is publicly hosted: do not paste private schemas.</sub>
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
[Quickstart](#quickstart) · [Repository layout](#repository-layout) · [Commands](#commands) ·
[Configuration](#configuration) · [API](#api) · [Results](#results) ·
[Model versioning](#model-versioning) · [Cloud equivalents](#tooling-and-cloud-equivalents) ·
[Roadmap](#roadmap)

## What is TuneQL

TuneQL fine-tunes a small open LLM for **text-to-SQL**: given an English question and a
database schema, it answers with **one read-only SQL query**. Every step (data, LoRA
training, evaluation, registration, serving) is versioned, measured and repeatable.

- **Versioned data:** the original dataset stays byte-identical; DVC tracks it and the cleaned splits.
- **Traceable runs:** each MLflow run records params, curves, git commit, data version and prompt version.
- **Fair evaluation:** both models answer the same frozen test set; the SQL is *executed* and the results compared, with a paired significance test.
- **Quality gate:** a model is registered only if it beats the base model, and promoted only if it beats production.
- **Guarded serving:** FastAPI in front of vLLM; only single, read-only queries leave the API.
- **Model-agnostic, cloud-ready:** the base model is set only in `params.yaml`; every local tool maps to SageMaker / Vertex AI.

> **Status:** Qwen2.5-Coder-1.5B-Instruct + LoRA reaches **65.8%** execution accuracy
> (base: 49.4%) and is published on the Hugging Face Hub. Data, training, evaluation,
> registry, orchestration and serving are done and validated. CI (GitHub Actions) is
> built and waits for its first green run. See [Results](#results) and [PLAN.md](PLAN.md).

## How it works

The code follows the **FTI** pattern: three pipelines that share storage, never code.

| Pipeline | Does | Reads | Writes |
|---|---|---|---|
| **Feature** | Download, clean and split the data | Hugging Face dataset | `data/processed/` (DVC) |
| **Training** | Fine-tune, evaluate, apply the quality gate | `data/processed/` + base model | Adapter in the MLflow Model Registry |
| **Inference** | Serve guarded SQL, publish releases | Registry / adapter | API responses, Hugging Face Hub |

| # | Stage | Command | Output |
|---|---|---|---|
| 1 | Download, clean, split (stratified by query complexity) | `make data` | `data/raw/` (untouched), `data/processed/<profile>/` |
| 2 | LoRA fine-tune | `make train` | `models/<profile>/adapter/` + MLflow run |
| 3 | Base vs fine-tuned on the same test set | `make eval` | `reports/<profile>/eval.md` + MLflow metrics |
| 4 | Quality gate, then registry | `make register` | registry version, `candidate` / `production` alias |
| 5 | vLLM (base + adapter) behind a guarded API | `make up` | API `:8080`, vLLM `:8000`, MLflow `:5000` |

`make pipeline` runs stages 1–4 with ZenML.

```mermaid
flowchart LR
    HFD[(HF dataset)] --> RAW[(data/raw<br/>read-only)]
    RAW --> PREP[clean + split] --> PROC[(data/processed)]
    PROC --> TRAIN[LoRA SFT<br/>PEFT + TRL]
    HFM[(HF base model)] --> TRAIN
    TRAIN --> EVAL[evaluate] --> REG{quality gate}
    REG -->|passes| REGISTRY[(MLflow registry)]
    REGISTRY --> HUB[(HF Hub)]
    TRAIN -. lineage, metrics .-> MLFLOW[(MLflow tracking)]
    TRAIN --> ADAPTER[(LoRA adapter)]
    subgraph STACK [make up]
        API[FastAPI<br/>guardrails] --> VLLM[vLLM, GPU]
    end
    ADAPTER --> VLLM
```

**Tools:** DVC versions data · PEFT + TRL train the adapter · MLflow tracks runs and holds
the registry · ZenML orchestrates the pipelines · vLLM serves on the GPU · FastAPI applies
the guardrails · logs are structured JSON (never user content) · GitHub Actions runs CI.

## Quickstart

**Requirements**

- Linux, [uv](https://docs.astral.sh/uv/), `make`, git, ~10 GB free disk. Setup, tests and lint need no GPU.
- Training / evaluation: NVIDIA GPU with bf16 (Ampere or newer); the 1.5B model peaks at ~5.2 GB VRAM.
- Serving (`make up`): Docker, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), ~40 GB more disk (vLLM image ~36 GB).

```bash
git clone https://github.com/stefanoppp/TuneQL.git tuneql && cd tuneql
make setup                   # Python 3.12 env with uv, ZenML init
make test                    # unit tests, models are mocked

make pipeline                # smoke run: data -> train -> eval -> register (~3 min)
make pipeline PROFILE=full   # real run (~46 min on an RTX 4080 Super)

make mlflow                  # runs, curves, registry -> http://localhost:5000
make zenml                   # pipeline runs           -> http://127.0.0.1:8237

make up                      # MLflow :5000, vLLM :8000, API :8080 (first start pulls images)
make parity                  # vLLM and the local backend return the same SQL
make down                    # stop the stack
```

The first run downloads the dataset (~34 MB) and the base model (~3 GB) into `.cache/`.
Reports land in `reports/<profile>/eval.md`. Try the API at http://localhost:8080/docs.
No GPU? `API_INFERENCE_BACKEND=fake make serve` runs the API with a canned answer.

## Repository layout

```
tuneql/
├── Makefile, params.yaml      # entry points / all pipeline parameters
├── dvc.yaml, dvc.lock         # data stages and their pinned outputs
├── compose.yaml, docker/      # serving stack (MLflow + vLLM + API) / API image (no torch)
├── .github/workflows/ci.yml    # CI: install, compile, test
├── src/text2sql/
│   ├── core/                  # pure logic: SQLite helpers, prompt, output parsing, guardrails
│   ├── config/                # params.yaml loader, registry naming, API settings (API_*)
│   ├── modeling.py            # the only base-model loader
│   ├── tracking.py            # lineage: git commit, data md5, prompt version
│   ├── feature_pipeline/      # download, prepare
│   ├── training_pipeline/     # train, evaluate (metrics, report, charts), register + model card
│   ├── inference_pipeline/    # api/, generators/ (local, vllm, fake), parity, publish, space
│   └── orchestration/         # ZenML pipelines
├── tests/                     # mirrors src/, no GPU needed
├── space/                     # Gradio demo for Hugging Face Spaces
├── prompts/                   # versioned system prompts
├── docs/assets/               # logo, result charts (`make charts`)
├── data/raw/                  # DVC: original dataset, never edit by hand
├── data/processed/<profile>/  # DVC: cleaned splits + stats.json
├── models/, reports/          # generated: adapters / evaluation reports
├── mlflow.db, mlruns/         # generated: local MLflow store
└── PLAN.md, NOTES.md          # phases and acceptance criteria / session log
```

`tests/test_architecture.py` enforces that the three pipelines never import each other,
shared modules never import a pipeline, and no model id appears in `src/`.

**Changing the base model:** check its license, then edit the `model` section of
[`params.yaml`](params.yaml) (`name`, pinned `revision`, `license`, `dtype`) and run
`make pipeline`. Registry name (`text2sql-<model-slug>-lora`), model card and serving
follow. Models above ~3B need QLoRA to fit 16 GB (not implemented yet).

## Commands

| Command | What it does |
|---|---|
| `make setup` | Create the virtual env, initialize ZenML |
| `make data` / `train` / `eval` / `register` | Run one pipeline stage (see [How it works](#how-it-works)) |
| `make pipeline` | Stages 1–4 with ZenML |
| `make charts` | Draw the result charts into `docs/assets/results/` |
| `make publish` / `make space` | Dry run of the Hub release / demo Space; `CONFIRM=1` uploads |
| `make mlflow` / `make zenml` | MLflow UI / ZenML dashboard, no Docker |
| `make serve` | API without Docker at http://localhost:8080/docs |
| `make up` / `down` / `logs` | Start / stop / follow the Docker Compose stack |
| `make parity` | vLLM vs local backend on test data (stack running) |
| `make test` / `lint` / `format` | Tests / style and bug checks / auto-fix |
| `make reset-mlflow` | Delete the local MLflow store (all runs and versions) |

All targets accept `PROFILE=smoke|full` (default `smoke`). `make help` lists them all.

## Configuration

**Profiles** run the same code at two sizes and never share files (data, adapters,
reports, registry entries):

| Profile | Train / validation / test | Epochs | Time | Use |
|---|---|---|---|---|
| `smoke` | 1,000 / 200 / 200 | 2 | ~3 min | Check the pipeline after a change |
| `full` | 66,870 / 1,000 / 3,071 | 1 | ~46 min | Real runs, published to the Hub |

**Parameters** live only in [`params.yaml`](params.yaml). **Secrets** come only from
environment variables: copy `.env.example` to `.env` (gitignored).

| Variable | Used by | Purpose |
|---|---|---|
| `HF_TOKEN` | `make publish` / `space` with `CONFIRM=1` | Hugging Face token with write access |
| `HF_REPO_ID` | `make publish`, `make space` | Model repo, e.g. `your-username/TuneQL` |
| `HF_SPACE_ID` | `make space` | Demo Space (optional, defaults to `HF_REPO_ID`) |
| `API_*` | `make serve` | Backend, adapter, vLLM URL, limits, timeout (see `.env.example`) |

## API

```bash
curl -s localhost:8080/v1/generate -H 'content-type: application/json' -d '{
  "question": "How many employees work in each department?",
  "schema": "CREATE TABLE employees (id INT, name TEXT, department TEXT);"
}'
```

```json
{"sql": "SELECT department, COUNT(*) FROM employees GROUP BY department;",
 "model": "text2sql", "prompt_version": "v1",
 "latency_ms": 180.4, "usage": {"prompt_tokens": 61, "completion_tokens": 14}}
```

Values are illustrative. `model` is the adapter vLLM serves (`make up`) or, with the
local backend, the registry name and training run. OpenAPI docs at `/docs`; every
response carries an `X-Request-ID` header.

**Guardrails:** non-empty question and schema under a length limit, generation capped in
tokens and time, and the answer must parse (sqlglot, SQLite) as **one read-only query**.
DML hidden in a CTE, `PRAGMA` and `ATTACH` are rejected; unsafe SQL is never returned.

**Errors** share one format, `{"error": {"code", "message", "request_id"}}`:

| Status | Codes |
|---|---|
| 422 | Bad input: `invalid_request`, `empty_question`, `empty_schema`, `question_too_long`, `schema_too_long` |
| 422 | Unsafe answer: `not_read_only`, `multiple_statements`, `invalid_sql` |
| 503 / 504 | `model_unavailable` (backend down) / `timeout` (`API_REQUEST_TIMEOUT_S`) |
| 500 | `internal_error` (logged with traceback, details hidden) |

**Design:** routes → `SQLService` → `core` (prompt, guardrails) and the `SQLGenerator`
port. Backends (`local`, `vllm`, `fake`) are adapters behind it, so a SageMaker or Vertex AI
endpoint would be one more class. vLLM takes 40% of VRAM by default
(`VLLM_GPU_MEMORY_UTILIZATION=0.5 make up` to change it).

## Results

Qwen2.5-Coder-1.5B-Instruct + LoRA (registry v1, `production`), `full` profile: 3,071
held-out questions, greedy decoding, same prompt for both models (margin of error
±1.8 points). Source: [reports/full/eval.md](reports/full/eval.md).

**Method:** execution accuracy (main metric) runs the generated and the gold SQL on the
example's SQLite database and compares the rows. Also reported: SQL that runs, exact
match, clean format, a breakdown by query complexity, and the questions the adapter
fixed and broke (exact McNemar test).

![Base vs fine-tuned: execution accuracy 49.4% to 65.8%, SQL that runs 89.5% to 99.0%, exact match 26.0% to 36.3%](docs/assets/results/overall.png)

Fine-tuning fixed 646 questions and broke 142 (McNemar p = 1.6e-77): the gain is not noise.

![Per-question change: 1,376 correct before and after, 646 fixed, 142 broken, 907 wrong before and after](docs/assets/results/paired.png)

Every complexity class improves, most on aggregations and joins; window functions and
subqueries remain the weak spot.

![Execution accuracy by query complexity, base vs fine-tuned](docs/assets/results/complexity.png)

Validation loss tracks training loss to the end (0.156 vs 0.157): no sign of overfitting.

![Train and validation loss during fine-tuning](docs/assets/results/loss.png)

**Benchmarks** (same data, prompt, LoRA settings and test set; one RTX 4080 Super, 16 GB):

| Base model | Base | Fine-tuned | Training | Peak VRAM |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 40.1% | 61.8% | 14 min 17 s | 2.13 GB |
| **Qwen2.5-Coder-1.5B-Instruct** | 49.4% | **65.8%** | 42 min 15 s | 5.19 GB |

Coder-1.5B run: 18.5 M trainable parameters (LoRA r=16, alpha=32), 85 MB adapter,
1 epoch at batch 16, evaluation 4 min 9 s (2 × 3,071 generations), 46 min 24 s end to end.
Serving, measured on the earlier 0.5B adapter: vLLM vs local parity 47/50 (94%,
threshold 90%), 88 ms per API request, `DELETE` rejected with 422.

## Model versioning

Every run that beats the base model becomes a version of `text2sql-<model-slug>-lora`
in the MLflow registry (`-smoke` suffix for smoke runs). `candidate` is the latest
version that passed the gate; `production` is the best so far, compared only on the
same test set. Rollback = point `production` to an older version.

`make publish` uploads `production` to one Hugging Face repo: `full` → branch `main`,
tags `v1`, `v2`…; `smoke` → branch `smoke`, tags `smoke-v1`…. A release holds the adapter,
an auto-generated model card (metrics, hyperparameters, lineage, limitations, license),
the evaluation report and the system prompt. Dry run unless `CONFIRM=1`.

**Demo Space:** `make space` builds a Gradio app that serves the latest `vN` release with
the same prompt, guardrails and generation code as the API, and runs the SQL on an
in-memory SQLite database. It is configured only through `DEMO_*` Space variables (see
[`space/settings.py`](space/settings.py)), so a duplicated Space can serve any adapter.

## Data

[`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
(Apache-2.0), pinned to a commit. Cleaning keeps read-only queries that run on SQLite,
drops broken rows and duplicates, and removes test questions seen in training. Splits
are stratified by query complexity. Details in the [data card](data/README.md).

## Tooling and cloud equivalents

| Area | Local tool | AWS | GCP |
|---|---|---|---|
| Data versioning | DVC | S3 versioning / SageMaker Feature Store | GCS / Vertex AI Datasets |
| Data preparation | HF Datasets + scikit-learn | SageMaker Processing Jobs | Vertex AI Custom Jobs / Dataflow |
| Training | PEFT + TRL | SageMaker Training Jobs | Vertex AI Custom Training |
| Tracking + registry | MLflow | SageMaker Experiments + Model Registry | Vertex AI Experiments + Model Registry |
| Orchestration | ZenML | SageMaker Pipelines | Vertex AI Pipelines |
| Evaluation | custom, execution-based | SageMaker Clarify / Bedrock evaluation | Vertex AI Gen AI Evaluation |
| Serving | vLLM + FastAPI, Docker Compose | SageMaker Endpoints (LMI/vLLM) | Vertex AI Endpoints (vLLM) |
| Guardrails | sqlglot read-only policy, input limits | Bedrock Guardrails | Model Armor |
| Logging | structured JSON logs | CloudWatch Logs | Cloud Logging |
| CI | GitHub Actions (install, compile, tests) | CodePipeline / CodeBuild | Cloud Build |
| Model hub | Hugging Face Hub | S3 + Model Registry | Model Garden |
| Public demo | Gradio on HF Spaces | SageMaker Endpoint + app | Vertex AI Endpoint + Cloud Run |

## Roadmap

- [x] Versioned data, LoRA training, evaluation, registry, Hub publishing
- [x] Serving: FastAPI guardrails + vLLM in Docker Compose (parity 94%)
- [x] ZenML orchestration (both profiles run end to end)
- [x] Model-agnostic FTI layout; Qwen2.5-Coder-1.5B-Instruct (65.8%, published)
- [x] Public Gradio demo on Hugging Face Spaces
- [ ] CI: GitHub Actions (install, compile, tests) built; first green run pending
- [ ] Serve the registry's `production` version (today `make up` serves the latest adapter on disk)
- [ ] Shadow / canary releases between adapter versions
- [ ] Real use case: larger base model (QLoRA), then DPO

## License

Apache-2.0. The base model (Qwen2.5-Coder-1.5B-Instruct) and the dataset
(gretelai/synthetic_text_to_sql) are also Apache-2.0.
