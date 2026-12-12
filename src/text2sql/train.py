"""Fine-tune the base model with LoRA and log the run to MLflow.

Run with `make train` (add PROFILE=full for the real run). Reads the `model`
and `train` sections of params.yaml.
"""

import json
import time
from pathlib import Path

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from text2sql.config import load_params, parse_profile, profile_paths
from text2sql.prompt import build_training_example, load_prompt
from text2sql.tracking import run_tags

EXPERIMENT = "text2sql-sft"

# Training-log keys from the Hugging Face trainer -> metric names in MLflow.
CURVES = {"loss": "train_loss", "eval_loss": "validation_loss", "learning_rate": "learning_rate"}


def load_examples(path: Path, prompt) -> Dataset:
    with open(path) as f:
        records = [json.loads(line) for line in f]
    return Dataset.from_list([build_training_example(prompt, r) for r in records])


def curve_points(log_history: list[dict]) -> list[tuple[str, float, int]]:
    """Turn the trainer's log history into (metric, value, step) points for MLflow."""
    return [
        (metric, entry[key], entry["step"])
        for entry in log_history
        for key, metric in CURVES.items()
        if key in entry
    ]


def folder_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def run(profile: str) -> str:
    """Train the adapter for `profile` and return the MLflow run id."""
    params = load_params()
    model_params, train_params = params["model"], params["train"]
    lora_params = train_params["lora"]
    epochs = params["profiles"][profile]["epochs"]
    paths = profile_paths(profile)

    prompt = load_prompt(train_params["prompt_file"])
    train_dataset = load_examples(paths.train_file, prompt)
    validation_dataset = load_examples(paths.validation_file, prompt)

    tokenizer = AutoTokenizer.from_pretrained(
        model_params["name"], revision=model_params["revision"]
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_params["name"], revision=model_params["revision"], dtype=torch.bfloat16
    )

    # Base weights stay frozen; only the small A/B matrices in every linear layer are trained.
    lora_config = LoraConfig(
        r=lora_params["r"],
        lora_alpha=lora_params["alpha"],
        lora_dropout=lora_params["dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    training_config = SFTConfig(
        output_dir=str(paths.adapter),
        num_train_epochs=epochs,  # one epoch = one full pass over the training set
        per_device_train_batch_size=train_params["batch_size"],
        per_device_eval_batch_size=train_params["batch_size"],
        learning_rate=train_params["learning_rate"],
        warmup_steps=train_params["warmup_ratio"],  # a value below 1 means "fraction of all steps"
        lr_scheduler_type=train_params["lr_scheduler"],
        max_length=train_params["max_length"],
        seed=train_params["seed"],
        bf16=True,
        # Fractions of the total steps, so both profiles get comparable curves.
        logging_steps=0.02,  # ~50 points on the training curves
        eval_strategy="steps",
        eval_steps=0.1,  # validation loss 10 times per run
        save_strategy="no",  # we save the final adapter ourselves
        report_to="none",  # we log to MLflow explicitly below
    )
    trainer = SFTTrainer(
        model=model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.set_tags({"profile": profile, **run_tags(paths.train_file, prompt.version)})
        mlflow.log_params(
            {
                "base_model": model_params["name"],
                "base_revision": model_params["revision"],
                "train_examples": len(train_dataset),
                "validation_examples": len(validation_dataset),
                "epochs": epochs,
                **{k: v for k, v in train_params.items() if k != "lora"},
                **{f"lora_{k}": v for k, v in lora_params.items()},
            }
        )

        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        trainer.train()
        duration = time.perf_counter() - start

        for metric, value, step in curve_points(trainer.state.log_history):
            mlflow.log_metric(metric, value, step=step)

        trainer.save_model(str(paths.adapter))
        tokenizer.save_pretrained(str(paths.adapter))
        # Lets evaluation and registration attach their results to this run.
        (paths.adapter / "run_info.json").write_text(json.dumps({"run_id": run.info.run_id}))

        trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        summary = {
            "train_minutes": round(duration / 60, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "trainable_params_m": round(trainable / 1e6, 2),
            "adapter_size_mb": round(folder_size_mb(paths.adapter), 1),
            "final_validation_loss": trainer.evaluate()["eval_loss"],
        }
        mlflow.log_metrics(summary)
        mlflow.log_artifacts(str(paths.adapter), artifact_path="adapter")
        mlflow.log_artifact(train_params["prompt_file"], artifact_path="prompt")
        print(json.dumps(summary, indent=2))
        return run.info.run_id


def main() -> None:
    run(parse_profile("Fine-tune the base model with LoRA."))


if __name__ == "__main__":
    main()
