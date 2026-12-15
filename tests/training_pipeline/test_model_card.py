from text2sql.training_pipeline.model_card import render_model_card

PARAMS = {
    "model": {"name": "org/Some-Model-1B", "revision": "abc123", "license": "mit"},
    "data": {
        "dataset": "gretelai/synthetic_text_to_sql",
        "revision": "def456",
        "license": "apache-2.0",
        "test_size": 200,
    },
    "train": {"prompt_file": "prompts/text2sql_v1.yaml"},
}
RUN_PARAMS = {
    "base_model": "logged-by-train.py",  # real runs have extra params; must not clash
    "train_examples": "1000",
    "lora_r": "16",
    "lora_alpha": "32",
    "lora_dropout": "0.05",
    "epochs": "2",
    "batch_size": "16",
    "learning_rate": "0.0002",
    "warmup_ratio": "0.05",
    "lr_scheduler": "cosine",
    "max_length": "512",
}
METRICS = {"test_examples": 200.0} | {
    f"{prefix}_{name}": value
    for prefix in ("base", "eval")
    for name, value in [("execution_match", 0.5), ("executes", 0.9), ("exact_match", 0.25)]
}
TAGS = {
    "git_commit": "c0ffee",
    "data_version": "md5hash",
    "prompt_version": "v1",
    "git_dirty": "False",
}


def test_card_has_hub_metadata_metrics_and_lineage():
    card = render_model_card("my-model", PARAMS, RUN_PARAMS, METRICS, TAGS, run_id="run42")

    assert card.startswith("---\nlicense: mit\nbase_model: org/Some-Model-1B")
    assert "library_name: peft" in card
    assert "| Execution accuracy | 50.0% | **50.0%** |" in card
    assert "0.0002, 5% linear warmup, cosine decay" in card
    assert "200 held-out test examples" in card
    for value in ("c0ffee", "md5hash", "v1", "run42", "abc123"):
        assert value in card


def test_card_flags_runs_trained_with_uncommitted_changes():
    dirty = TAGS | {"git_dirty": "True"}
    card = render_model_card("my-model", PARAMS, RUN_PARAMS, METRICS, dirty, run_id="run42")
    assert "`c0ffee` + uncommitted changes" in card
