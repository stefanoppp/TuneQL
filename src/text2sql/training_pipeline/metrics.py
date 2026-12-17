"""Scoring of model answers against the gold SQL. Pure functions, no model needed."""

import sqlite3
from collections import Counter
from math import comb

from text2sql.core.output import extract_sql, is_clean_format, normalize_sql
from text2sql.core.sql import execute

METRICS = ("execution_match", "exact_match", "executes", "clean_format")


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
    return {k: round(sum(s[k] for s in scores) / len(scores), 3) for k in METRICS}


def paired_outcomes(base: list[dict], tuned: list[dict]) -> dict[str, int]:
    """How each test question moved between the base and the fine-tuned model."""
    counts = {"both_correct": 0, "fixed": 0, "broken": 0, "both_wrong": 0}
    for b, t in zip(base, tuned, strict=True):
        before, after = bool(b["execution_match"]), bool(t["execution_match"])
        if before:
            counts["both_correct" if after else "broken"] += 1
        else:
            counts["fixed" if after else "both_wrong"] += 1
    return counts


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
