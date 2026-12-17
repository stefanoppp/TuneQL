from collections import Counter

from text2sql.feature_pipeline.prepare import (
    complexity_mix,
    filter_valid,
    rejection_reason,
    shuffled_records,
    stratified_split,
    to_record,
    train_keys,
)


def clean(rows, seed=0, for_test=False):
    return filter_valid(shuffled_records(rows, seed), for_test)


def make_row(
    row_id,
    sql,
    context="CREATE TABLE t (x INT); INSERT INTO t VALUES (1);",
    question=None,
    complexity="basic SQL",
):
    return {
        "id": row_id,
        "sql_complexity": complexity,
        "sql_prompt": question or f"question {row_id}?",
        "sql_context": context,
        "sql": sql,
    }


def test_to_record_keeps_only_needed_columns():
    record = to_record(make_row(1, "SELECT x FROM t;") | {"sql_explanation": "ignored"})
    assert set(record) == {"id", "complexity", "question", "schema", "data", "sql"}
    assert record["schema"] == "CREATE TABLE t (x INT);"
    assert record["data"] == "INSERT INTO t VALUES (1);"


def test_rejects_queries_that_modify_data():
    record = to_record(make_row(1, "DELETE FROM t;"))
    assert rejection_reason(record, for_test=False) == "not_a_select"


def test_rejects_sql_from_other_dialects():
    record = to_record(make_row(1, "SELECT NOW() - INTERVAL 1 DAY FROM t;"))
    assert rejection_reason(record, for_test=False) == "fails_in_sqlite"


def test_examples_without_data_are_fine_for_training_but_not_for_testing():
    record = to_record(make_row(1, "SELECT x FROM t;", context="CREATE TABLE t (x INT);"))
    assert rejection_reason(record, for_test=False) is None
    assert rejection_reason(record, for_test=True) == "no_data"


def test_cleaning_is_reproducible_and_counts_rejections():
    rows = [make_row(i, "SELECT x FROM t;") for i in range(10)] + [make_row(99, "DROP TABLE t;")]

    first, stats = clean(rows, seed=7)
    second, _ = clean(rows, seed=7)

    assert first == second
    assert len(first) == 10
    assert stats == {"kept": 10, "not_a_select": 1}


def test_to_record_trims_whitespace():
    record = to_record(make_row(1, "  SELECT x FROM t;\n", question="  How many?  "))
    assert record["question"] == "How many?"
    assert record["sql"] == "SELECT x FROM t;"


def test_rejects_examples_with_missing_fields():
    record = to_record(make_row(1, "   "))
    assert rejection_reason(record, for_test=False) == "missing_field"


def test_drops_duplicate_questions_on_the_same_schema():
    rows = [
        make_row(1, "SELECT x FROM t;", question="How many?"),
        make_row(2, "SELECT COUNT(*) FROM t;", question="how  MANY?"),
    ]
    kept, stats = clean(rows)
    assert len(kept) == 1
    assert stats == {"kept": 1, "duplicate": 1}


def test_test_examples_seen_in_train_are_rejected():
    seen = train_keys({"sql_prompt": ["How many rows?"], "sql": ["SELECT COUNT(*) FROM t;"]})

    same_question = to_record(make_row(1, "SELECT x FROM t;", question="how many ROWS?"))
    same_sql = to_record(make_row(2, "select count(*) from t;", question="Count the rows"))
    new = to_record(make_row(3, "SELECT x FROM t;", question="Show x"))

    assert rejection_reason(same_question, for_test=True, seen_in_train=seen) == "seen_in_train"
    assert rejection_reason(same_sql, for_test=True, seen_in_train=seen) == "seen_in_train"
    assert rejection_reason(new, for_test=True, seen_in_train=seen) is None


def pool(counts: dict[str, int]) -> list[dict]:
    """Cleaned records with the given number of examples per complexity."""
    rows, next_id = [], 0
    for complexity, n in counts.items():
        for _ in range(n):
            rows.append(make_row(next_id, "SELECT x FROM t;", complexity=complexity))
            next_id += 1
    return [to_record(r) for r in rows]


def test_split_keeps_the_complexity_mix():
    records = pool({"basic SQL": 60, "aggregation": 30, "window functions": 10})

    chosen, rest = stratified_split(records, size=20, seed=0)

    assert complexity_mix(chosen) == {"aggregation": 6, "basic SQL": 12, "window functions": 2}
    assert len(rest) == 80


def test_split_is_reproducible_and_disjoint():
    records = pool({"basic SQL": 30, "aggregation": 20})

    chosen, rest = stratified_split(records, size=10, seed=3)
    again, _ = stratified_split(records, size=10, seed=3)

    assert chosen == again
    assert not {r["id"] for r in chosen} & {r["id"] for r in rest}
    assert Counter(r["id"] for r in chosen + rest) == Counter(r["id"] for r in records)


def test_size_none_or_too_large_takes_every_record():
    records = pool({"basic SQL": 5, "aggregation": 5})
    for size in (None, 10, 50):
        chosen, rest = stratified_split(records, size=size, seed=0)
        assert chosen == records and rest == []
