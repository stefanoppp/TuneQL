from unittest.mock import MagicMock, call

import pytest

from text2sql.inference_pipeline.publish import (
    TagExistsError,
    adapt_model_card,
    hub_revision,
    stage_files,
    upload,
)
from text2sql.training_pipeline.model_card import CARD_TEMPLATE


def make_artifacts(root):
    for name in [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "training_args.bin",
    ]:
        (root / "adapter").mkdir(exist_ok=True)
        (root / "adapter" / name).write_text("x")
    (root / "evaluation").mkdir()
    (root / "evaluation" / "eval.md").write_text("x")
    (root / "prompt").mkdir()
    (root / "prompt" / "text2sql_v1.yaml").write_text("x")


def test_stages_a_flat_folder_with_the_prompt_and_without_pickles(tmp_path):
    artifacts, staging = tmp_path / "artifacts", tmp_path / "staging"
    artifacts.mkdir()
    staging.mkdir()
    make_artifacts(artifacts)

    stage_files(artifacts, staging)

    assert sorted(p.name for p in staging.iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "eval.md",
        "text2sql_v1.yaml",
    ]


def test_missing_artifact_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="adapter/README.md"):
        stage_files(tmp_path, tmp_path)


def test_full_goes_to_main_and_other_profiles_to_their_own_branch():
    assert hub_revision("full", "3") == ("main", "v3")
    assert hub_revision("smoke", "3") == ("smoke", "smoke-v3")


def test_card_usage_points_at_the_exact_release():
    card = adapt_model_card(CARD_TEMPLATE, "user/TuneQL", "main", "v3")

    assert 'PeftModel.from_pretrained(base, "user/TuneQL", revision="v3")' in card
    assert "Smoke build" not in card


def test_non_main_card_carries_a_notice_before_usage():
    card = adapt_model_card(CARD_TEMPLATE, "user/TuneQL", "smoke", "smoke-v1")

    assert 'revision="smoke-v1"' in card
    assert card.index("Smoke build") < card.index("## Usage")
    assert card.count("Smoke build") == 1


def test_card_keeps_a_placeholder_when_the_repo_is_not_set():
    assert '"<this-repo>", revision="v1"' in adapt_model_card(CARD_TEMPLATE, "", "main", "v1")


def hub_with_tags(*names):
    api = MagicMock()
    refs = MagicMock()
    refs.tags = [MagicMock() for _ in names]
    for ref, name in zip(refs.tags, names, strict=True):
        ref.name = name
    api.list_repo_refs.return_value = refs
    return api


def test_upload_refuses_to_reuse_a_tag(tmp_path):
    api = hub_with_tags("v1")

    with pytest.raises(TagExistsError, match="v1 already exists"):
        upload(api, tmp_path, "user/TuneQL", "main", "v1", "msg")
    api.upload_folder.assert_not_called()


def test_upload_to_main_does_not_create_a_branch(tmp_path):
    api = hub_with_tags("v0")

    upload(api, tmp_path, "user/TuneQL", "main", "v1", "msg")

    api.create_branch.assert_not_called()
    api.upload_folder.assert_called_once_with(
        folder_path=tmp_path,
        repo_id="user/TuneQL",
        revision="main",
        commit_message="msg",
        delete_patterns="*",
    )
    api.create_tag.assert_called_once_with("user/TuneQL", tag="v1", revision="main")


def test_upload_to_a_profile_branch_creates_it_before_uploading(tmp_path):
    api = hub_with_tags()

    upload(api, tmp_path, "user/TuneQL", "smoke", "smoke-v1", "msg")

    names = [c[0] for c in api.method_calls]
    assert names == [
        "create_repo",
        "list_repo_refs",
        "create_branch",
        "upload_folder",
        "create_tag",
    ]
    assert api.create_branch.call_args == call("user/TuneQL", branch="smoke", exist_ok=True)
    assert api.upload_folder.call_args.kwargs["revision"] == "smoke"
    assert api.create_tag.call_args.kwargs["revision"] == "smoke"
