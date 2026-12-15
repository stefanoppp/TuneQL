from text2sql.feature_pipeline.prepare import (
    rejection_reason,
    shuffled_records,
    take_valid,
    to_record,
    train_keys,
)


def sample(rows, size, seed, for_test):
    return take_valid(shuffled_records(rows, seed), size, for_test)


def make_row(
    row_id, sql, context="CREATE TABLE t (x INT); INSERT INTO t VALUES (1);", question=None
):
    return {
        "id": row_id,
        "sql_complexity": "basic SQL",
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


def test_sample_is_reproducible_and_counts_rejections():
    rows = [make_row(i, "SELECT x FROM t;") for i in range(10)] + [make_row(99, "DROP TABLE t;")]

    # Ask for more than available so every row gets checked.
    first, stats = sample(rows, size=20, seed=7, for_test=False)
    second, _ = sample(rows, size=20, seed=7, for_test=False)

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
    kept, stats = sample(rows, size=10, seed=0, for_test=False)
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


def test_size_none_keeps_every_valid_example():
    rows = [make_row(i, "SELECT x FROM t;") for i in range(5)] + [make_row(9, "DROP TABLE t;")]
    kept, stats = sample(rows, size=None, seed=0, for_test=False)
    assert len(kept) == 5
    assert stats == {"kept": 5, "not_a_select": 1}


def test_validation_and_train_never_overlap():
    rows = [make_row(i, "SELECT x FROM t;") for i in range(20)]
    stream, already_kept = shuffled_records(rows, seed=1), set()

    validation, _ = take_valid(stream, 5, for_test=False, already_kept=already_kept)
    train, _ = take_valid(stream, None, for_test=False, already_kept=already_kept)

    assert len(validation) == 5 and len(train) == 15
    assert not {r["id"] for r in validation} & {r["id"] for r in train}
