"""Turn a raw model answer into SQL.

Shared by evaluation and the API, so both judge exactly the same SQL.
"""

import re

from text2sql.core.sql import split_statements

CODE_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(output: str) -> str:
    """Pull the SQL out of a model answer (markdown fences, trailing text)."""
    match = CODE_FENCE.search(output)
    text = (match.group(1) if match else output).strip()
    statements = split_statements(text)
    return statements[0] if statements else text


def normalize_sql(sql: str) -> str:
    """Lowercase, collapse whitespace, drop the trailing semicolon: for text comparisons."""
    return " ".join(sql.lower().split()).rstrip(";").strip()


def is_clean_format(output: str) -> bool:
    """True if the model answered with bare SQL, as the system prompt asks."""
    text = output.strip()
    return "```" not in text and text.upper().startswith(("SELECT", "WITH"))
