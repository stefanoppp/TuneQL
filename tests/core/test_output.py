from text2sql.core.output import extract_sql, is_clean_format


def test_extract_sql_strips_markdown_and_explanations():
    output = "Here you go:\n```sql\nSELECT * FROM t;\n```\nThis selects everything."
    assert extract_sql(output) == "SELECT * FROM t;"


def test_extract_sql_keeps_only_the_first_statement():
    assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1;"


def test_clean_format_rejects_markdown():
    assert is_clean_format("SELECT 1;")
    assert not is_clean_format("```sql\nSELECT 1;\n```")
