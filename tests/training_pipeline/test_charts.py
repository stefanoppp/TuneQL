from text2sql.training_pipeline.charts import (
    complexity_rows,
    paired_outcomes,
    plot_complexity,
    plot_losses,
    plot_overall,
    plot_paired,
)


def scored(complexity, match):
    return {
        "complexity": complexity,
        "execution_match": match,
        "exact_match": False,
        "executes": True,
        "clean_format": True,
    }


def pair(complexity, base, tuned):
    return {"base": scored(complexity, base), "fine_tuned": scored(complexity, tuned)}


PREDICTIONS = [
    pair("basic SQL", True, True),
    pair("basic SQL", False, True),
    pair("basic SQL", False, True),
    pair("aggregation", True, False),
    pair("aggregation", False, False),
]


def test_paired_outcomes_count_every_question_once():
    assert paired_outcomes(PREDICTIONS) == {
        "both_correct": 1,
        "fixed": 2,
        "broken": 1,
        "both_wrong": 1,
    }


def test_complexity_rows_best_fine_tuned_class_first():
    assert complexity_rows(PREDICTIONS) == [
        ("basic SQL", 3, 1 / 3, 1.0),
        ("aggregation", 2, 0.5, 0.0),
    ]


def test_every_chart_is_written(tmp_path):
    plot_overall(PREDICTIONS, tmp_path / "overall.png")
    plot_complexity(PREDICTIONS, tmp_path / "complexity.png")
    plot_paired(PREDICTIONS, tmp_path / "paired.png")
    history = {"train_loss": [(1, 0.3), (2, 0.2)], "validation_loss": [(2, 0.25)]}
    plot_losses(history, tmp_path / "loss.png")
    for name in ("overall", "complexity", "paired", "loss"):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")
