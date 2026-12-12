import pytest

from text2sql.evaluate import (
    extract_sql,
    is_clean_format,
    mcnemar_p_value,
    render_report,
    same_results,
    score,
    summarize,
)

RECORD = {
    "id": 1,
    "complexity": "aggregation",
    "schema": "CREATE TABLE t (x INT, g TEXT);",
    "data": "INSERT INTO t VALUES (1, 'a'), (2, 'a'), (5, 'b');",
    "sql": "SELECT g, SUM(x) FROM t GROUP BY g;",
}


def test_extract_sql_strips_markdown_and_explanations():
    output = "Here you go:\n```sql\nSELECT * FROM t;\n```\nThis selects everything."
    assert extract_sql(output) == "SELECT * FROM t;"


def test_extract_sql_keeps_only_the_first_statement():
    assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1;"


def test_clean_format_rejects_markdown():
    assert is_clean_format("SELECT 1;")
    assert not is_clean_format("```sql\nSELECT 1;\n```")


def test_row_order_matters_only_when_requested():
    assert same_results([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not same_results([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_float_noise_is_ignored():
    assert same_results([(0.1 + 0.2,)], [(0.3,)], ordered=True)


def test_equivalent_query_counts_as_correct_even_if_text_differs():
    result = score(RECORD, "SELECT g, SUM(x) AS total FROM t GROUP BY g")
    assert result["execution_match"]
    assert not result["exact_match"]


def test_wrong_and_broken_queries():
    wrong = score(RECORD, "SELECT g, MAX(x) FROM t GROUP BY g;")
    broken = score(RECORD, "SELECT DATE_SUB(NOW(), INTERVAL 1 DAY);")
    assert wrong["executes"] and not wrong["execution_match"]
    assert not broken["executes"] and not broken["execution_match"]


def test_summarize_averages_each_metric():
    scores = [score(RECORD, RECORD["sql"]), score(RECORD, "nonsense")]
    assert summarize(scores)["execution_match"] == 0.5


@pytest.mark.parametrize(
    ("fixed", "broken", "expected"),
    [(0, 0, 1.0), (5, 5, 1.0), (10, 0, 2 / 2**10)],
)
def test_mcnemar_p_value(fixed, broken, expected):
    assert mcnemar_p_value(fixed, broken) == pytest.approx(expected)


def test_report_contains_paired_comparison():
    base = [score(RECORD, "nonsense")]
    tuned = [score(RECORD, RECORD["sql"])]
    report = render_report(base, tuned, {"prompt_version": "v1"})
    assert "fixed 1" in report and "broke 0" in report
    assert "| aggregation | 1 | 0.0% | 100.0% |" in report
