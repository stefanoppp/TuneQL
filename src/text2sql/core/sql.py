"""Small SQLite helpers used to clean the dataset and to score model answers."""

import sqlite3
from contextlib import closing


def split_statements(script: str) -> list[str]:
    """Split a SQL script into statements.

    A plain split on ";" would break on values like 'a;b', so we keep joining
    pieces until SQLite itself says the statement is complete.
    """
    statements = []
    buffer = ""
    for piece in script.split(";"):
        buffer += piece + ";"
        if sqlite3.complete_statement(buffer):
            if buffer.strip(" \n;"):
                statements.append(buffer.strip())
            buffer = ""
    return statements


def split_context(context: str) -> tuple[str, str]:
    """Separate the schema (CREATE statements) from the data (INSERTs and the rest).

    The model only sees the schema. The data is used to run queries during evaluation.
    """
    schema, data = [], []
    for statement in split_statements(context):
        if statement.upper().startswith("CREATE"):
            schema.append(statement)
        else:
            data.append(statement)
    return "\n".join(schema), "\n".join(data)


def is_read_only(sql: str) -> bool:
    """True for a single SELECT (or WITH ... SELECT) statement.

    This is a cheap filter for the dataset. Serving uses the stricter,
    parser-based policy in `text2sql.core.guardrails`.
    """
    is_single_statement = len(split_statements(sql)) == 1
    return is_single_statement and sql.lstrip().upper().startswith(("SELECT", "WITH"))


MAX_STEPS = 10_000_000  # SQLite VM instructions; stops runaway queries from the model


def execute(schema: str, data: str, sql: str, max_steps: int = MAX_STEPS) -> list[tuple]:
    """Run `sql` against a throwaway in-memory database built from schema + data.

    Raises sqlite3.Error if any statement fails or the query takes more than
    `max_steps` instructions (e.g. an infinite recursive CTE).
    """
    return query(schema, data, sql, max_steps)[1]


def query(
    schema: str, data: str, sql: str, max_steps: int = MAX_STEPS
) -> tuple[list[str], list[tuple]]:
    """Like `execute`, but also returns the column names of the result."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema)
        db.executescript(data)

        calls = 0

        def too_long() -> bool:  # SQLite calls this every 1000 instructions
            nonlocal calls
            calls += 1
            return calls * 1000 > max_steps

        db.set_progress_handler(too_long, 1000)
        cursor = db.execute(sql)
        columns = [column[0] for column in cursor.description or ()]
        return columns, cursor.fetchall()
