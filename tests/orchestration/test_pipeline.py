"""The steps only wire existing functions together; check that wiring without a GPU."""

from text2sql.evaluation import evaluate
from text2sql.orchestration import pipeline
from text2sql.registry import register
from text2sql.training import train


def test_steps_call_the_profile_functions(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "run", lambda profile: calls.append(("train", profile)) or "run1")
    monkeypatch.setattr(evaluate, "run", lambda profile: calls.append(("eval", profile)) or {})
    monkeypatch.setattr(register, "run", lambda profile: calls.append(("register", profile)) or 3)

    assert pipeline.train_adapter.entrypoint("smoke", data_version="md5") == "run1"
    assert pipeline.evaluate_adapter.entrypoint("smoke", mlflow_run_id="run1") == {}
    assert pipeline.register_adapter.entrypoint("smoke", metrics={}) == 3
    assert calls == [("train", "smoke"), ("eval", "smoke"), ("register", "smoke")]
