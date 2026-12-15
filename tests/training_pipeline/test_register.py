import pytest

from text2sql.training_pipeline.register import passes_gate, same_test_set, should_promote


def test_gate_requires_beating_the_base_model():
    assert passes_gate({"eval_execution_match": 0.52, "base_execution_match": 0.42})
    assert not passes_gate({"eval_execution_match": 0.42, "base_execution_match": 0.42})


@pytest.mark.parametrize(
    ("new", "production", "expected"),
    [(0.5, None, True), (0.6, 0.5, True), (0.5, 0.5, False), (0.4, 0.5, False)],
)
def test_promotion_only_when_strictly_better(new, production, expected):
    assert should_promote(new, production) is expected


def test_scores_are_comparable_only_on_the_same_test_set():
    assert same_test_set({"test_data_version": "abc"}, {"test_data_version": "abc"})
    assert not same_test_set({"test_data_version": "abc"}, {"test_data_version": "xyz"})
