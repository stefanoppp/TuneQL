import pytest

from text2sql.config.settings import ServingSettings
from text2sql.inference_pipeline.space import (
    SPACE_FILES,
    latest_release,
    space_variables,
    stage_space,
)

PARAMS = {"model": {"name": "Org/Base-Model", "revision": "abc123", "dtype": "bfloat16"}}


def test_latest_release_picks_highest_version_tag():
    assert latest_release(["v2", "smoke-v9", "v10", "v1", "other"]) == "v10"


def test_latest_release_requires_a_release():
    with pytest.raises(ValueError, match="make publish"):
        latest_release(["smoke-v1"])


def test_space_variables_take_model_from_params_and_limits_from_settings():
    settings = ServingSettings(_env_file=None, max_question_chars=123, max_new_tokens=64)
    variables = space_variables(PARAMS, settings, "user/TuneQL", "v3")
    assert variables == {
        "DEMO_ADAPTER_REPO": "user/TuneQL",
        "DEMO_ADAPTER_REVISION": "v3",
        "DEMO_BASE_MODEL": "Org/Base-Model",
        "DEMO_BASE_MODEL_REVISION": "abc123",
        "DEMO_MAX_QUESTION_CHARS": "123",
        "DEMO_MAX_SCHEMA_CHARS": "8000",
        "DEMO_MAX_NEW_TOKENS": "64",
    }


def test_stage_space_lays_out_app_and_shared_code(tmp_path):
    variables = space_variables(PARAMS, ServingSettings(_env_file=None), "user/TuneQL", "v1")
    staged = {p.relative_to(tmp_path).as_posix() for p in stage_space(tmp_path, variables)}

    assert set(SPACE_FILES) <= staged
    assert {"text2sql/modeling.py", "text2sql/core/guardrails.py"} <= staged
    assert not any(name.endswith(".env") for name in staged)  # config lives in variables

    card = (tmp_path / "README.md").read_text()
    assert "{{" not in card
    assert "  - user/TuneQL\n  - Org/Base-Model" in card
    assert "revision `v1`" in card
