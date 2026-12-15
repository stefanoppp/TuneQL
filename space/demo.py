"""Demo logic: question + schema (+ sample rows) in, SQL and its result out.

Kept free of Gradio and torch so it can be unit-tested with a fake model. The
guardrails are the same ones the API applies (`text2sql.core`), plus one more:
visitors also send the setup script, so it may only create tables and insert rows.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from text2sql.core.guardrails import GuardrailViolation, InputLimits, check_input, check_read_only
from text2sql.core.output import extract_sql
from text2sql.core.prompt import Message, Prompt, build_messages
from text2sql.core.sql import query

Generate = Callable[[list[Message]], str]  # chat messages -> raw model answer

MAX_ROWS = 100  # rows shown in the result table


@dataclass(frozen=True)
class DemoResult:
    status: str
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)


def check_setup_script(script: str, allowed: type[exp.Expression], code: str) -> None:
    """Allow only `allowed` statements, so the script cannot touch files or run long.

    Blocks e.g. ATTACH / VACUUM INTO (which write files) and INSERT ... SELECT
    (which could hide a runaway recursive query before the step limit applies).
    """
    try:
        statements = [s for s in sqlglot.parse(script, dialect="sqlite") if s is not None]
    except ParseError as error:
        raise GuardrailViolation(code, "The script is not valid SQLite.") from error
    for statement in statements:
        if not isinstance(statement, allowed):
            raise GuardrailViolation(code, f"Only {allowed.__name__.upper()} statements allowed.")
        if isinstance(statement, exp.Insert) and not isinstance(statement.expression, exp.Values):
            raise GuardrailViolation(code, "Rows must be given as INSERT ... VALUES.")


def answer(
    question: str,
    schema: str,
    data: str,
    *,
    prompt: Prompt,
    limits: InputLimits,
    generate: Generate,
) -> DemoResult:
    """Never raises for bad input or bad SQL: the outcome is reported in `status`."""
    try:
        check_input(question, schema, limits)
        if len(data) > limits.max_schema_chars:
            raise GuardrailViolation(
                "data_too_long", f"Sample rows are limited to {limits.max_schema_chars} characters."
            )
        check_setup_script(schema, exp.Create, "invalid_schema")
        check_setup_script(data, exp.Insert, "invalid_data")
    except GuardrailViolation as error:
        return DemoResult(status=f"Input rejected ({error.code}): {error}")

    raw = generate(build_messages(prompt, schema.strip(), question.strip()))
    sql = extract_sql(raw)
    try:
        check_read_only(sql)
    except GuardrailViolation as error:
        return DemoResult(status=f"Blocked by the guardrail ({error.code}): {error}", sql=sql)

    try:
        columns, rows = query(schema, data, sql)
    except sqlite3.Error as error:
        return DemoResult(status=f"Read-only SQL, but SQLite could not run it: {error}", sql=sql)

    shown = f" (showing the first {MAX_ROWS})" if len(rows) > MAX_ROWS else ""
    return DemoResult(
        status=f"Ran on SQLite: {len(rows)} row(s){shown}.",
        sql=sql,
        columns=columns,
        rows=rows[:MAX_ROWS],
    )
