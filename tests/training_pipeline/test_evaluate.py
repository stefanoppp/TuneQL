import pytest

from text2sql.training_pipeline.metrics import (
    mcnemar_p_value,
    paired_outcomes,
    same_results,
    score,
    summarize,
)
from text2sql.training_pipeline.report import render_report

RECORD = {
    "id": 1,
    "complexity": "aggregation",
    "schema": "CREATE TABLE t (x INT, g TEXT);",
    "data": "INSERT INTO t VALUES (1, 'a'), (2, 'a'), (5, 'b');",
    "sql": "SELECT g, SUM(x) FROM t GROUP BY g;",
}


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


def test_paired_outcomes_count_every_question_once():
    def scored(match):
        return {"execution_match": match}

    pairs = [(True, True), (False, True), (False, True), (True, False), (False, False)]
    base = [scored(b) for b, _ in pairs]
    tuned = [scored(t) for _, t in pairs]
    assert paired_outcomes(base, tuned) == {
        "both_correct": 1,
        "fixed": 2,
        "broken": 1,
        "both_wrong": 1,
    }
