"""Clean and sample the raw dataset into training and test files.

Reads the original files in data/raw/ (never modified) and writes a new,
derived dataset to data/processed/<profile>/. Run through DVC (`make data`).

Output (data/processed/<profile>/):
    train.jsonl       from the original train split
    validation.jsonl  from the original train split, disjoint from train.jsonl
    test.jsonl        from the original test split
    stats.json        how many rows were kept or rejected, and why

Every line is one example: question, schema, data, sql.

Cleaning rules, in order (see data/README.md for the reasoning):
    missing_field    empty question, schema or SQL
    not_a_select     the gold SQL is not a single read-only query
    fails_in_sqlite  the gold SQL does not run on SQLite
    no_data          (test only) tables have no rows to check results against
    empty_result     (test only) the gold SQL returns no rows
    seen_in_train    (test only) same question or SQL exists in the train split
    duplicate        same question and schema already kept in this split
"""

import json
import random
import sqlite3
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from text2sql.config.params import RAW_DATA_DIR, load_params, parse_profile, profile_paths
from text2sql.core.sql import execute, is_read_only, split_context


def text_key(text: str) -> str:
    """Comparison key that ignores case and spacing differences."""
    return " ".join(text.lower().split())


def to_record(row: dict) -> dict:
    """Keep only the columns we need, with surrounding whitespace trimmed."""
    schema, data = split_context(row["sql_context"])
    return {
        "id": row["id"],
        "complexity": row["sql_complexity"],
        "question": row["sql_prompt"].strip(),
        "schema": schema,
        "data": data,
        "sql": row["sql"].strip(),
    }


def rejection_reason(
    record: dict, for_test: bool, seen_in_train: set[str] = frozenset()
) -> str | None:
    """Return why a record is unusable, or None if it is fine."""
    if not (record["question"] and record["schema"] and record["sql"]):
        return "missing_field"
    if not is_read_only(record["sql"]):
        return "not_a_select"
    try:
        rows = execute(record["schema"], record["data"], record["sql"])
    except sqlite3.Error:
        return "fails_in_sqlite"

    if not for_test:
        return None
    # On empty tables almost any query returns nothing, so a wrong answer would
    # look correct. Test examples need real data to be meaningful.
    if not record["data"]:
        return "no_data"
    if not rows:
        return "empty_result"
    # A test question the model already saw in training inflates the score.
    if text_key(record["question"]) in seen_in_train or text_key(record["sql"]) in seen_in_train:
        return "seen_in_train"
    return None


def shuffled_records(rows, seed: int):
    """Yield the raw rows as records, in a seeded random order."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for index in order:
        yield to_record(rows[index])


def take_valid(
    records,
    size: int | None,
    for_test: bool,
    seen_in_train: set[str] = frozenset(),
    already_kept: set | None = None,
) -> tuple[list[dict], Counter]:
    """Consume `records` until `size` valid ones are kept (every valid one if size is None).

    `already_kept` can be shared between calls, so the same example never ends up
    in two sets (e.g. validation and train).
    """
    already_kept = set() if already_kept is None else already_kept
    kept, stats = [], Counter()
    for record in records:
        reason = rejection_reason(record, for_test, seen_in_train)

        key = (text_key(record["schema"]), text_key(record["question"]))
        if reason is None and key in already_kept:
            reason = "duplicate"

        stats[reason or "kept"] += 1
        if reason is None:
            kept.append(record)
            already_kept.add(key)
            if len(kept) == size:
                break
    return kept, stats


def train_keys(train_rows) -> set[str]:
    """Every question and SQL of the full original train split, not only our sample.

    Using the full split keeps the test set stable when train_size changes.
    """
    return {text_key(q) for q in train_rows["sql_prompt"]} | {
        text_key(s) for s in train_rows["sql"]
    }


def write_jsonl(records: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    profile = parse_profile("Clean and sample the raw dataset.")
    params = load_params()
    seed, sizes = params["data"]["seed"], params["profiles"][profile]
    paths = profile_paths(profile)

    raw_files = {split: str(RAW_DATA_DIR / name) for split, name in params["data"]["files"].items()}
    raw = load_dataset("parquet", data_files=raw_files)

    # Validation and train both come from the original train split. They read from
    # the same shuffled stream and share `already_kept`, so they never overlap.
    train_stream = shuffled_records(raw["train"], seed)
    already_kept = set()
    validation, validation_stats = take_valid(
        train_stream, sizes["validation_size"], for_test=False, already_kept=already_kept
    )
    train, train_stats = take_valid(
        train_stream, sizes["train_size"], for_test=False, already_kept=already_kept
    )
    test, test_stats = take_valid(
        shuffled_records(raw["test"], seed),
        sizes["test_size"],
        for_test=True,
        seen_in_train=train_keys(raw["train"]),
    )

    paths.data.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, paths.train_file)
    write_jsonl(validation, paths.validation_file)
    write_jsonl(test, paths.test_file)
    stats = {
        "train": dict(train_stats),
        "validation": dict(validation_stats),
        "test": dict(test_stats),
    }
    (paths.data / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
