"""Generate the Hugging Face model card (README.md) from the MLflow run."""

CARD_TEMPLATE = """\
---
license: {license}
base_model: {base_model}
library_name: peft
datasets:
  - {dataset}
language:
  - en
pipeline_tag: text-generation
tags:
  - text-to-sql
  - lora
  - sft
  - trl
---

# {model_name}

LoRA adapter for **{base_model}** that translates English questions into SQLite
queries, given the database schema.

> Portfolio model: built to demonstrate an end-to-end MLOps pipeline.
> Not intended for production use.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base_model}", revision="{base_revision}")
model = PeftModel.from_pretrained(base, "<this-repo>")
tokenizer = AutoTokenizer.from_pretrained("{base_model}", revision="{base_revision}")
```

Use the prompt in `{prompt_file}` (version `{prompt_version}`): system message +
`Schema: ... Question: ...` user message. The model answers with SQL only.

## Training data

[{dataset}](https://huggingface.co/datasets/{dataset}) ({data_license}), revision
`{dataset_revision}`, filtered to read-only queries that run in SQLite.
{train_examples} training examples.

## Training procedure

Supervised fine-tuning (TRL `SFTTrainer`), loss on the SQL answer only.

| Hyperparameter | Value |
|---|---|
| LoRA rank / alpha / dropout | {lora_r} / {lora_alpha} / {lora_dropout} |
| Target modules | all linear layers |
| Epochs | {epochs} |
| Batch size | {batch_size} |
| Learning rate (peak) | {learning_rate}, {warmup_ratio:.0%} linear warmup, {lr_scheduler} decay |
| Max sequence length | {max_length} |

## Evaluation

{test_examples} held-out test examples, greedy decoding. Execution accuracy runs the
generated and the gold SQL on the example's SQLite database and compares the rows.

| Metric | Base model | This adapter |
|---|---|---|
| Execution accuracy | {base_execution_match:.1%} | **{eval_execution_match:.1%}** |
| SQL runs without error | {base_executes:.1%} | {eval_executes:.1%} |
| Exact match | {base_exact_match:.1%} | {eval_exact_match:.1%} |

## Lineage

| | |
|---|---|
| Base model revision | `{base_revision}` |
| Code (git commit) | {code_version} |
| Training data version (md5) | `{data_version}` |
| Prompt version | `{prompt_version}` |
| MLflow run | `{run_id}` |

## Limitations

- Trained on synthetic, English-only data; real user questions are messier.
- Weak on window functions, multiple joins and subqueries.
- Generated SQL must be validated before running it (read-only policy, timeouts).

## License

`{license}`, the license of the base model ({base_model}). Training data: `{data_license}`.
"""


def render_model_card(
    model_name: str, params: dict, run_params: dict, metrics: dict, tags: dict, run_id: str
) -> str:
    """Fill the template. `run_params`, `metrics` and `tags` come straight from the MLflow run."""
    hyperparameters = [
        "train_examples", "epochs", "batch_size", "learning_rate", "max_length", "lr_scheduler",
        "lora_r", "lora_alpha", "lora_dropout",
    ]  # fmt: skip
    metric_names = [
        f"{prefix}_{name}"
        for prefix in ("base", "eval")
        for name in ("execution_match", "executes", "exact_match")
    ]
    lineage = ["data_version", "prompt_version"]

    # A commit hash only reproduces the run if nothing was left uncommitted.
    code_version = f"`{tags['git_commit']}`"
    if tags.get("git_dirty") == "True":
        code_version += " + uncommitted changes"

    return CARD_TEMPLATE.format(
        model_name=model_name,
        base_model=params["model"]["name"],
        base_revision=params["model"]["revision"],
        dataset=params["data"]["dataset"],
        dataset_revision=params["data"]["revision"],
        license=params["model"]["license"],
        data_license=params["data"]["license"],
        test_examples=int(metrics["test_examples"]),
        prompt_file=params["train"]["prompt_file"].split("/")[-1],
        run_id=run_id,
        warmup_ratio=float(run_params["warmup_ratio"]),
        **{name: run_params[name] for name in hyperparameters},
        **{name: metrics[name] for name in metric_names},
        **{name: tags[name] for name in lineage},
        code_version=code_version,
    )
