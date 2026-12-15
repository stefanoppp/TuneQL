"""Compare the base model and the fine-tuned adapter on the frozen test set.

Run with `make eval` (add PROFILE=full for the real run). Writes
reports/<profile>/eval.md and logs the metrics to the MLflow run that trained
the adapter. Scoring lives in `metrics.py`, the report in `report.py`.
"""

import json

from text2sql.config.params import load_params, parse_profile, profile_paths
from text2sql.core.prompt import build_messages, load_prompt
from text2sql.tracking import file_md5, load_run_id
from text2sql.training_pipeline.metrics import score, summarize
from text2sql.training_pipeline.report import render_report


def run(profile: str) -> dict[str, dict[str, float]]:
    """Evaluate base vs fine-tuned for `profile`; return both metric summaries. Needs a GPU."""
    # Heavy imports live here so this module stays importable without a GPU.
    import mlflow
    import torch

    from text2sql.modeling import generate_batch, load_for_inference

    params = load_params()
    paths = profile_paths(profile)
    prompt = load_prompt(params["train"]["prompt_file"])
    with open(paths.test_file) as f:
        records = [json.loads(line) for line in f]
    conversations = [build_messages(prompt, r["schema"], r["question"]) for r in records]

    # Same questions, same prompt, greedy decoding: the adapter is the only difference.
    scores = {}
    for name, adapter in [("base", None), ("fine_tuned", str(paths.adapter))]:
        model, tokenizer = load_for_inference(params["model"], adapter)
        outputs = generate_batch(model, tokenizer, conversations, **params["eval"])
        scores[name] = [score(r, o) for r, o in zip(records, outputs, strict=True)]
        del model
        torch.cuda.empty_cache()

    run_id = load_run_id(paths.adapter)
    header = {
        "profile": profile,
        "base_model": f"{params['model']['name']}@{params['model']['revision'][:7]}",
        "adapter_run_id": run_id,
        "test_examples": len(records),
        "test_data_version": file_md5(paths.test_file),
        "prompt_version": prompt.version,
    }
    paths.reports.mkdir(parents=True, exist_ok=True)
    report = render_report(scores["base"], scores["fine_tuned"], header)
    (paths.reports / "eval.md").write_text(report)
    with open(paths.reports / "predictions.jsonl", "w") as f:
        for b, t in zip(scores["base"], scores["fine_tuned"], strict=True):
            f.write(json.dumps({"base": b, "fine_tuned": t}, ensure_ascii=False) + "\n")

    with mlflow.start_run(run_id=run_id):
        for name, prefix in [("base", "base_"), ("fine_tuned", "eval_")]:
            mlflow.log_metrics({prefix + k: v for k, v in summarize(scores[name]).items()})
        mlflow.log_metric("test_examples", len(records))
        mlflow.set_tag("test_data_version", header["test_data_version"])
        mlflow.log_artifacts(str(paths.reports), artifact_path="evaluation")
    print(report)
    return {name: summarize(results) for name, results in scores.items()}


def main() -> None:
    run(parse_profile("Compare the base model and the fine-tuned adapter."))


if __name__ == "__main__":
    main()
