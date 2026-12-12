from pathlib import Path

from text2sql.config import load_params, profile_paths, registered_model_name

PARAMS_FILE = Path(__file__).parents[1] / "params.yaml"


def test_profiles_never_share_files():
    smoke, full = profile_paths("smoke"), profile_paths("full")
    assert {smoke.data, smoke.adapter, smoke.reports}.isdisjoint(
        {full.data, full.adapter, full.reports}
    )


def test_smoke_models_get_their_own_registry_entry():
    assert registered_model_name("full") == "text2sql-qwen2.5-0.5b-lora"
    assert registered_model_name("smoke") == "text2sql-qwen2.5-0.5b-lora-smoke"


def test_every_profile_defines_split_sizes_and_epochs():
    params = load_params(PARAMS_FILE)
    for profile in params["profiles"].values():
        assert set(profile) == {"train_size", "validation_size", "test_size", "epochs"}
