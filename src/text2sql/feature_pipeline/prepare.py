"""Clean and sample the raw dataset into training and test files.

Reads the original files in data/raw/ (never modified) and writes a new,
derived dataset to data/processed/<profile>/. Run through DVC (`make data`).

Output (data/processed/<profile>/):
    train.jsonl       from the original train split
    validation.jsonl  from the original train split, disjoint from train.jsonl
    test.jsonl        from the original test split
    stats.json        rejected rows and why, split sizes, complexity mix per split

Every line is one example: question, schema, data, sql.

Sampling is stratified by `complexity` (scikit-learn), so every split keeps the
same mix of query types as the cleaned pool, even small ones like the smoke test set.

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
from sklearn.model_selection import train_test_split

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


def filter_valid(
    records, for_test: bool, seen_in_train: set[str] = frozenset()
) -> tuple[list[dict], Counter]:
    """Keep every usable, non-duplicate record; count the rest by rejection reason."""
    already_kept, kept, stats = set(), [], Counter()
    for record in records:
        reason = rejection_reason(record, for_test, seen_in_train)

        key = (text_key(record["schema"]), text_key(record["question"]))
        if reason is None and key in already_kept:
            reason = "duplicate"

        stats[reason or "kept"] += 1
        if reason is None:
            kept.append(record)
            already_kept.add(key)
    return kept, stats


def stratified_split(
    records: list[dict], size: int | None, seed: int
) -> tuple[list[dict], list[dict]]:
    """Split off `size` records with the same complexity mix as `records`; return (chosen, rest).

    `size` None, or not smaller than the pool, takes every record.
    """
    if size is None or size >= len(records):
        return list(records), []
    chosen, rest = train_test_split(
        records,
        train_size=size,
        stratify=[r["complexity"] for r in records],
        random_state=seed,
    )
    return chosen, rest


def complexity_mix(records: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(r["complexity"] for r in records).items()))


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

    # Validation and train both come from the original train split: one cleaned
    # pool, split once, so they never overlap.
    train_pool, train_rejected = filter_valid(shuffled_records(raw["train"], seed), for_test=False)
    validation, train_pool = stratified_split(train_pool, sizes["validation_size"], seed)
    train, _ = stratified_split(train_pool, sizes["train_size"], seed)
    test_pool, test_rejected = filter_valid(
        shuffled_records(raw["test"], seed), for_test=True, seen_in_train=train_keys(raw["train"])
    )
    test, _ = stratified_split(test_pool, sizes["test_size"], seed)

    paths.data.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, paths.train_file)
    write_jsonl(validation, paths.validation_file)
    write_jsonl(test, paths.test_file)
    splits = {"train": train, "validation": validation, "test": test}
    stats = {
        "rows": {
            "original_train_split": dict(train_rejected),
            "original_test_split": dict(test_rejected),
        },
        "sizes": {name: len(records) for name, records in splits.items()},
        "complexity": {name: complexity_mix(records) for name, records in splits.items()},
    }
    (paths.data / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
