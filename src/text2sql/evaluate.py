"""Compare the base model and the fine-tuned adapter on the frozen test set.

Run with `make eval` (add PROFILE=full for the real run). Writes
reports/<profile>/eval.md and logs the metrics to the MLflow run that trained
the adapter.
"""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from math import comb

from text2sql.sql import execute, split_statements

CODE_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


# --- Scoring (pure functions, unit-tested) ---


def extract_sql(output: str) -> str:
    """Pull the SQL out of a model answer (markdown fences, trailing text)."""
    match = CODE_FENCE.search(output)
    text = (match.group(1) if match else output).strip()
    statements = split_statements(text)
    return statements[0] if statements else text


def is_clean_format(output: str) -> bool:
    """True if the model answered with bare SQL, as the system prompt asks."""
    text = output.strip()
    return "```" not in text and text.upper().startswith(("SELECT", "WITH"))


def normalize_sql(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";").strip()


def _normalize_row(row: tuple) -> tuple:
    return tuple(round(v, 4) if isinstance(v, float) else v for v in row)


def same_results(gold_rows: list[tuple], predicted_rows: list[tuple], ordered: bool) -> bool:
    gold = [_normalize_row(r) for r in gold_rows]
    predicted = [_normalize_row(r) for r in predicted_rows]
    return gold == predicted if ordered else Counter(gold) == Counter(predicted)


def score(record: dict, output: str) -> dict:
    predicted_sql = extract_sql(output)
    gold_rows = execute(record["schema"], record["data"], record["sql"])
    try:
        predicted_rows = execute(record["schema"], record["data"], predicted_sql)
        executes = True
    except sqlite3.Error:
        predicted_rows, executes = [], False

    ordered = "order by" in record["sql"].lower()
    return {
        "id": record["id"],
        "complexity": record["complexity"],
        "output": output,
        "executes": executes,
        "execution_match": executes and same_results(gold_rows, predicted_rows, ordered),
        "exact_match": normalize_sql(predicted_sql) == normalize_sql(record["sql"]),
        "clean_format": is_clean_format(output),
    }


def summarize(scores: list[dict]) -> dict[str, float]:
    keys = ["execution_match", "exact_match", "executes", "clean_format"]
    return {k: round(sum(s[k] for s in scores) / len(scores), 3) for k in keys}


def mcnemar_p_value(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar test on paired results.

    Only examples where the two models disagree carry information: `fixed`
    (fine-tuned right, base wrong) vs `broken` (the opposite).
    """
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


# --- Report ---


def by_complexity(scores: list[dict]) -> dict[str, float]:
    groups = defaultdict(list)
    for s in scores:
        groups[s["complexity"]].append(s["execution_match"])
    return {name: (sum(v) / len(v), len(v)) for name, v in sorted(groups.items())}


def render_report(base: list[dict], tuned: list[dict], header: dict) -> str:
    base_summary, tuned_summary = summarize(base), summarize(tuned)
    pairs = [(b["execution_match"], t["execution_match"]) for b, t in zip(base, tuned, strict=True)]
    fixed = sum(t and not b for b, t in pairs)
    broken = sum(b and not t for b, t in pairs)

    lines = ["# Evaluation report", ""]
    lines += [f"- **{k}:** `{v}`" for k, v in header.items()]
    lines += ["", "## Overall", "", "| Metric | Base | Fine-tuned | Δ |", "|---|---|---|---|"]
    for metric in base_summary:
        b, t = base_summary[metric], tuned_summary[metric]
        lines.append(f"| {metric} | {b:.1%} | {t:.1%} | {t - b:+.1%} |")

    p_value = mcnemar_p_value(fixed, broken)
    lines += [
        "",
        f"Paired comparison: fine-tuning **fixed {fixed}** examples and **broke {broken}** "
        f"(exact McNemar p = {p_value:.2g}).",
        "",
        "## Execution accuracy by complexity",
        "",
        "| Complexity | n | Base | Fine-tuned |",
        "|---|---|---|---|",
    ]
    base_groups, tuned_groups = by_complexity(base), by_complexity(tuned)
    for name, (tuned_acc, n) in tuned_groups.items():
        lines.append(f"| {name} | {n} | {base_groups[name][0]:.1%} | {tuned_acc:.1%} |")
    lines += [
        "",
        "## Metric definitions",
        "",
        "- **execution_match**: generated SQL returns the same rows as the gold SQL "
        "(order-sensitive only when the gold query has ORDER BY). Main metric.",
        "- **exact_match**: same SQL text after lowercasing and whitespace normalization.",
        "- **executes**: generated SQL runs without error in SQLite.",
        "- **clean_format**: the answer is bare SQL, no markdown or explanations "
        "(markdown is stripped before scoring, so the base model is not penalized twice).",
    ]
    return "\n".join(lines) + "\n"


# --- Entry point (needs a GPU) ---


def run(profile: str) -> dict[str, dict[str, float]]:
    """Evaluate base vs fine-tuned for `profile`; return both metric summaries."""
    # Heavy imports live here so the scoring functions above stay importable without a GPU.
    import mlflow
    import torch

    from text2sql.config import load_params, profile_paths
    from text2sql.generate import generate_sql, load_model
    from text2sql.prompt import load_prompt
    from text2sql.tracking import file_md5

    params = load_params()
    paths = profile_paths(profile)
    prompt = load_prompt(params["train"]["prompt_file"])
    with open(paths.test_file) as f:
        records = [json.loads(line) for line in f]

    # Same questions, same prompt, greedy decoding: the adapter is the only difference.
    scores = {}
    for name, adapter in [("base", None), ("fine_tuned", str(paths.adapter))]:
        model, tokenizer = load_model(params["model"], adapter)
        outputs = generate_sql(model, tokenizer, prompt, records, **params["eval"])
        scores[name] = [score(r, o) for r, o in zip(records, outputs, strict=True)]
        del model
        torch.cuda.empty_cache()

    run_id = json.loads((paths.adapter / "run_info.json").read_text())["run_id"]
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
    from text2sql.config import parse_profile

    run(parse_profile("Compare the base model and the fine-tuned adapter."))


if __name__ == "__main__":
    main()
