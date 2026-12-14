from pathlib import Path

from text2sql.core.prompt import build_messages, build_training_example, load_prompt

PROMPT = load_prompt(Path(__file__).parents[2] / "prompts" / "text2sql_v1.yaml")


def test_prompt_file_has_a_version():
    assert PROMPT.version == "v1"


def test_training_example_is_a_three_message_conversation():
    messages = build_messages(
        PROMPT,
        schema="CREATE TABLE t (x INT);",
        question="How many rows?",
        sql="SELECT COUNT(*) FROM t;",
    )

    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "CREATE TABLE t (x INT);" in messages[1]["content"]
    assert "How many rows?" in messages[1]["content"]
    assert messages[2]["content"] == "SELECT COUNT(*) FROM t;"


def test_inference_prompt_has_no_answer():
    messages = build_messages(PROMPT, "CREATE TABLE t (x INT);", "How many rows?")
    assert [m["role"] for m in messages] == ["system", "user"]


def test_training_example_splits_prompt_and_completion():
    record = {"schema": "CREATE TABLE t (x INT);", "question": "How many?", "sql": "SELECT 1;"}
    example = build_training_example(PROMPT, record)

    assert [m["role"] for m in example["prompt"]] == ["system", "user"]
    assert example["completion"] == [{"role": "assistant", "content": "SELECT 1;"}]
