import pytest

from text2sql.registry.publish import stage_files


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
