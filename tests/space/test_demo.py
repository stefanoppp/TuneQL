"""Demo logic of the Space (space/demo.py), with a fake model instead of the LLM."""

import sys
from pathlib import Path

import pytest

from text2sql.core.guardrails import InputLimits
from text2sql.core.prompt import Prompt

sys.path.insert(0, str(Path(__file__).parents[2] / "space"))
from demo import MAX_ROWS, answer  # noqa: E402

PROMPT = Prompt(version="v1", system="SQL only.", user_template="{schema}\n{question}")
LIMITS = InputLimits(max_question_chars=100, max_schema_chars=500)
SCHEMA = "CREATE TABLE t (x INT, name TEXT);"
DATA = "INSERT INTO t VALUES (1, 'a'), (2, 'b');"


def model_answering(text: str):
    calls = []

    def generate(messages):
        calls.append(messages)
        return text

    generate.calls = calls
    return generate


def run(question="Sum of x?", schema=SCHEMA, data=DATA, model_output="SELECT SUM(x) AS s FROM t"):
    generate = model_answering(model_output)
    result = answer(question, schema, data, prompt=PROMPT, limits=LIMITS, generate=generate)
    return result, generate.calls


def test_valid_question_returns_sql_and_rows():
    result, calls = run(model_output="```sql\nSELECT SUM(x) AS s FROM t;\n```")
    assert result.sql == "SELECT SUM(x) AS s FROM t;"
    assert (result.columns, result.rows) == (["s"], [(3,)])
    assert calls[0][1]["content"] == f"{SCHEMA}\nSum of x?"  # same prompt as training


def test_write_query_is_blocked_and_never_run():
    result, _ = run(model_output="DELETE FROM t")
    assert "not_read_only" in result.status
    assert result.sql.startswith("DELETE") and result.rows == []


def test_sql_that_sqlite_rejects_is_reported():
    result, _ = run(model_output="SELECT missing FROM t")
    assert "could not run" in result.status and result.rows == []


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"question": " "}, "empty_question"),
        ({"question": "x" * 101}, "question_too_long"),
        ({"data": "INSERT INTO t VALUES (1, 'a');" * 20}, "data_too_long"),
        ({"schema": "ATTACH DATABASE 'f.db' AS f"}, "invalid_schema"),
        ({"schema": SCHEMA + " DROP TABLE t;"}, "invalid_schema"),
        ({"data": "VACUUM INTO 'copy.db'"}, "invalid_data"),
        ({"data": "INSERT INTO t SELECT * FROM t"}, "invalid_data"),
    ],
)
def test_bad_input_is_rejected_before_the_model(kwargs, code):
    result, calls = run(**kwargs)
    assert code in result.status
    assert calls == [] and result.sql == ""


def test_empty_sample_rows_are_allowed():
    result, _ = run(data="")
    assert (result.columns, result.rows) == (["s"], [(None,)])


def test_result_table_is_capped():
    values = ", ".join(f"({i}, 'n')" for i in range(MAX_ROWS + 5))
    limits = InputLimits(max_question_chars=100, max_schema_chars=10_000)
    result = answer(
        "All?",
        SCHEMA,
        f"INSERT INTO t VALUES {values};",
        prompt=PROMPT,
        limits=limits,
        generate=model_answering("SELECT x FROM t"),
    )
    assert len(result.rows) == MAX_ROWS
    assert f"{MAX_ROWS + 5} row(s)" in result.status
