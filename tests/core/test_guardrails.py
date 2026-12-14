import pytest

from text2sql.core.guardrails import GuardrailViolation, InputLimits, check_input, check_read_only

LIMITS = InputLimits(max_question_chars=20, max_schema_chars=50)
SCHEMA = "CREATE TABLE t (x INT);"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t;",
        "with c AS (SELECT 1 AS x) SELECT x FROM c",
        "SELECT x FROM t UNION SELECT x FROM u",
        "SELECT x FROM t WHERE x IN (SELECT y FROM u) ORDER BY x LIMIT 5",
    ],
)
def test_read_only_queries_pass(sql):
    check_read_only(sql)


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("DROP TABLE t;", "not_read_only"),
        ("DELETE FROM t WHERE x = 1", "not_read_only"),
        ("UPDATE t SET x = 2", "not_read_only"),
        ("INSERT INTO t VALUES (1)", "not_read_only"),
        ("WITH c AS (SELECT 1) DELETE FROM t", "not_read_only"),  # DML behind a CTE
        ("PRAGMA writable_schema = 1", "not_read_only"),
        ("ATTACH DATABASE 'other.db' AS o", "not_read_only"),
        ("SELECT 1; DROP TABLE t;", "multiple_statements"),
        ("", "invalid_sql"),
        ("SELECT FROM WHERE (", "invalid_sql"),
    ],
)
def test_unsafe_or_invalid_sql_is_rejected(sql, code):
    with pytest.raises(GuardrailViolation) as error:
        check_read_only(sql)
    assert error.value.code == code


def test_input_within_limits_passes():
    check_input("How many rows?", SCHEMA, LIMITS)


@pytest.mark.parametrize(
    ("question", "schema", "code"),
    [
        ("   ", SCHEMA, "empty_question"),
        ("How many?", "", "empty_schema"),
        ("x" * 21, SCHEMA, "question_too_long"),
        ("How many?", "x" * 51, "schema_too_long"),
    ],
)
def test_bad_input_is_rejected(question, schema, code):
    with pytest.raises(GuardrailViolation) as error:
        check_input(question, schema, LIMITS)
    assert error.value.code == code
