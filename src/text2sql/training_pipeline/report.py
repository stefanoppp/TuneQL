"""Markdown evaluation report: base vs fine-tuned, overall and by query complexity."""

from collections import defaultdict

from text2sql.training_pipeline.metrics import mcnemar_p_value, summarize


def by_complexity(scores: list[dict]) -> dict[str, tuple[float, int]]:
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
