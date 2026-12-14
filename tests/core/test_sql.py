import sqlite3

import pytest

from text2sql.core.sql import execute, is_read_only, split_context, split_statements


def test_split_statements_ignores_semicolons_inside_strings():
    script = "INSERT INTO t VALUES ('a;b'); SELECT 1;"
    assert split_statements(script) == ["INSERT INTO t VALUES ('a;b');", "SELECT 1;"]


def test_split_context_separates_schema_from_data():
    context = "CREATE TABLE t (x INT); INSERT INTO t VALUES (1); CREATE TABLE u (y INT);"
    schema, data = split_context(context)
    assert schema == "CREATE TABLE t (x INT);\nCREATE TABLE u (y INT);"
    assert data == "INSERT INTO t VALUES (1);"


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT * FROM t;", True),
        ("  with c AS (SELECT 1) SELECT * FROM c", True),
        ("DELETE FROM t;", False),
        ("SELECT 1; DROP TABLE t;", False),
    ],
)
def test_is_read_only(sql, expected):
    assert is_read_only(sql) is expected


def test_execute_returns_rows():
    schema, data = "CREATE TABLE t (x INT);", "INSERT INTO t VALUES (1), (2);"
    assert execute(schema, data, "SELECT SUM(x) FROM t") == [(3,)]


def test_execute_raises_on_invalid_sql():
    with pytest.raises(sqlite3.Error):
        execute("CREATE TABLE t (x INT);", "", "SELECT DATE_SUB(NOW(), INTERVAL 1 YEAR) FROM t")


def test_execute_stops_runaway_queries():
    infinite = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    )
    with pytest.raises(sqlite3.Error):
        execute("", "", infinite, max_steps=100_000)
