from pathlib import Path

from text2sql.config.params import load_params, profile_paths, registered_model_name
from text2sql.config.settings import ServingSettings

PARAMS_FILE = Path(__file__).parents[2] / "params.yaml"


def test_profiles_never_share_files():
    smoke, full = profile_paths("smoke"), profile_paths("full")
    assert {smoke.data, smoke.adapter, smoke.reports}.isdisjoint(
        {full.data, full.adapter, full.reports}
    )


def test_registry_name_derives_from_the_base_model():
    assert registered_model_name("full", "Org/Some-Model-1.5B-Instruct") == (
        "text2sql-some-model-1.5b-instruct-lora"
    )
    assert registered_model_name("smoke", "Org/Some-Model-1.5B-Instruct") == (
        "text2sql-some-model-1.5b-instruct-lora-smoke"
    )


def test_model_section_is_complete():
    model = load_params(PARAMS_FILE)["model"]
    assert {"name", "revision", "license", "dtype"} <= set(model)
    assert len(model["revision"]) == 40, "pin the base model to a full commit hash"


def test_every_profile_defines_split_sizes_and_epochs():
    params = load_params(PARAMS_FILE)
    for profile in params["profiles"].values():
        assert set(profile) == {"train_size", "validation_size", "test_size", "epochs"}


def test_blank_env_values_fall_back_to_defaults(tmp_path, monkeypatch):
    # Real environment variables win over .env: clear them so only the file counts.
    for var in ("API_ADAPTER_DIR", "API_INFERENCE_BACKEND", "API_MAX_NEW_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("API_ADAPTER_DIR=\nAPI_INFERENCE_BACKEND=vllm\nAPI_MAX_NEW_TOKENS=128\n")
    settings = ServingSettings(_env_file=env)
    assert settings.adapter_dir is None
    assert (settings.inference_backend, settings.max_new_tokens) == ("vllm", 128)
