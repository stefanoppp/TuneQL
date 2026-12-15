"""The steps only wire existing functions together; check that wiring without a GPU."""

import pytest

from text2sql.orchestration import pipeline
from text2sql.training_pipeline import evaluate, register, train


def test_steps_call_the_profile_functions(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "run", lambda profile: calls.append(("train", profile)) or "run1")
    monkeypatch.setattr(evaluate, "run", lambda profile: calls.append(("eval", profile)) or {})
    monkeypatch.setattr(register, "run", lambda profile: calls.append(("register", profile)) or 3)

    assert pipeline.train_adapter.entrypoint("smoke", data_version="md5") == "run1"
    assert pipeline.evaluate_adapter.entrypoint("smoke", mlflow_run_id="run1") == {}
    assert pipeline.register_adapter.entrypoint("smoke", metrics={}) == 3
    assert calls == [("train", "smoke"), ("eval", "smoke"), ("register", "smoke")]


def test_training_pipeline_needs_the_features(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no data/processed here

    with pytest.raises(FileNotFoundError, match="feature pipeline"):
        pipeline.load_features.entrypoint("smoke")


def test_training_pipeline_reads_the_features_version(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    train_file = tmp_path / "data" / "processed" / "smoke" / "train.jsonl"
    train_file.parent.mkdir(parents=True)
    train_file.write_text("{}\n")

    assert len(pipeline.load_features.entrypoint("smoke")) == 32  # an md5
