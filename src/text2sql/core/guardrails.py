"""Serving guardrails: limits on what goes into the model and what comes out of it.

Pure functions with no web or model dependency, so the policy can be unit-tested
and reused (API today, batch jobs or an agent tomorrow).

The SQL policy is an allow-list: one statement, and that statement must be a
query (SELECT, WITH ... SELECT, UNION ...). Anything else is rejected, including
DML hidden behind a CTE (`WITH x AS (...) DELETE ...`), PRAGMA and ATTACH.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Nodes that must never appear anywhere in the tree, even nested inside a query.
FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
)


class GuardrailViolation(ValueError):
    """A request or a model answer broke the serving policy.

    `code` is stable and machine-readable (clients and dashboards group by it);
    the message is for humans.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class InputLimits:
    max_question_chars: int
    max_schema_chars: int


def check_input(question: str, schema: str, limits: InputLimits) -> None:
    """Reject empty or oversized inputs before they reach the model."""
    if not question.strip():
        raise GuardrailViolation("empty_question", "The question is empty.")
    if not schema.strip():
        raise GuardrailViolation("empty_schema", "The schema is empty.")
    if len(question) > limits.max_question_chars:
        raise GuardrailViolation(
            "question_too_long",
            f"The question has {len(question)} characters; the limit is "
            f"{limits.max_question_chars}.",
        )
    if len(schema) > limits.max_schema_chars:
        raise GuardrailViolation(
            "schema_too_long",
            f"The schema has {len(schema)} characters; the limit is {limits.max_schema_chars}.",
        )


def check_read_only(sql: str, dialect: str = "sqlite") -> None:
    """Accept only a single read-only query; raise GuardrailViolation otherwise."""
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s is not None]
    except ParseError as error:
        raise GuardrailViolation("invalid_sql", "The model answer is not valid SQL.") from error

    if not statements:
        raise GuardrailViolation("invalid_sql", "The model answer contains no SQL.")
    if len(statements) > 1:
        raise GuardrailViolation("multiple_statements", "Only a single SQL statement is allowed.")

    statement = statements[0]
    if not isinstance(statement, exp.Query) or statement.find(*FORBIDDEN_NODES):
        raise GuardrailViolation("not_read_only", "Only read-only queries (SELECT) are allowed.")
