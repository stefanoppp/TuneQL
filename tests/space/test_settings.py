"""Environment-driven settings of the Space (space/settings.py)."""

import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parents[2] / "space"))
from settings import DemoSettings, base_model_params  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("DEMO_"):
            monkeypatch.delenv(key)


def test_settings_come_from_demo_variables(monkeypatch):
    monkeypatch.setenv("DEMO_ADAPTER_REPO", "user/adapter")
    monkeypatch.setenv("DEMO_ADAPTER_REVISION", "v2")
    monkeypatch.setenv("DEMO_MAX_NEW_TOKENS", "64")
    settings = DemoSettings(_env_file=None)
    assert (settings.adapter_repo, settings.adapter_revision) == ("user/adapter", "v2")
    assert settings.max_new_tokens == 64
    assert settings.max_question_chars == 500  # API default


def test_adapter_repo_is_required():
    with pytest.raises(ValidationError):
        DemoSettings(_env_file=None)


def test_base_model_defaults_to_the_adapter_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Org/From-Adapter"})
    )
    settings = DemoSettings(_env_file=None, adapter_repo="user/adapter")
    params = base_model_params(settings, tmp_path, "float32")
    assert params == {"name": "Org/From-Adapter", "revision": None, "dtype": "float32"}


def test_explicit_base_model_wins(tmp_path):
    settings = DemoSettings(
        _env_file=None,
        adapter_repo="user/adapter",
        base_model="Org/Pinned",
        base_model_revision="abc123",
    )
    params = base_model_params(settings, tmp_path, "bfloat16")
    assert params == {"name": "Org/Pinned", "revision": "abc123", "dtype": "bfloat16"}
