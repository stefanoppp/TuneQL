"""Local-vs-vLLM parity check with fake backends: no model, no GPU."""

import pytest

from text2sql.inference_pipeline.generators.fake import FakeGenerator
from text2sql.inference_pipeline.parity import compare

EXAMPLES = [
    ("1", [{"role": "user", "content": "How many rows?"}]),
    ("2", [{"role": "user", "content": "List the names."}]),
]


@pytest.mark.anyio
async def test_same_sql_agrees_despite_spacing_and_semicolon():
    report = await compare(
        EXAMPLES, FakeGenerator("SELECT  1;"), FakeGenerator("SELECT 1"), max_new_tokens=16
    )

    assert (report.total, report.matches, report.agreement) == (2, 2, 1.0)
    assert report.mismatches == []


@pytest.mark.anyio
async def test_different_answers_are_reported_by_example_id():
    report = await compare(
        EXAMPLES, FakeGenerator("SELECT a FROM t;"), FakeGenerator("SELECT b FROM t;"), 16
    )

    assert report.agreement == 0.0
    assert [m["id"] for m in report.mismatches] == ["1", "2"]
    assert report.mismatches[0]["local"] == "SELECT a FROM t;"
    assert report.mismatches[0]["vllm"] == "SELECT b FROM t;"


@pytest.mark.anyio
async def test_both_backends_receive_the_same_conversations():
    local, vllm = FakeGenerator(), FakeGenerator()

    await compare(EXAMPLES, local, vllm, max_new_tokens=16)

    assert local.calls == vllm.calls == [messages for _, messages in EXAMPLES]
