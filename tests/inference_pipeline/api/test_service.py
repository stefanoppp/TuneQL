from pathlib import Path

import pytest

from text2sql.core.guardrails import GuardrailViolation, InputLimits
from text2sql.core.prompt import load_prompt
from text2sql.inference_pipeline.api.service import GenerationTimeout, SQLService
from text2sql.inference_pipeline.generators.base import InferenceError
from text2sql.inference_pipeline.generators.fake import FakeGenerator

PROMPT = load_prompt(Path(__file__).parents[3] / "prompts" / "text2sql_v1.yaml")
SCHEMA = "CREATE TABLE t (x INT);"


def service_with(generator: FakeGenerator, timeout_s: float = 1.0) -> SQLService:
    return SQLService(generator, PROMPT, InputLimits(200, 500), 64, timeout_s)


@pytest.mark.anyio
async def test_returns_clean_sql_with_lineage():
    generator = FakeGenerator(answer="```sql\nSELECT COUNT(*) FROM t;\n```", model_id="m@v3")
    result = await service_with(generator).generate_sql("  How many rows? ", SCHEMA)

    assert result.sql == "SELECT COUNT(*) FROM t;"
    assert (result.model_id, result.prompt_version) == ("m@v3", "v1")
    # The model gets exactly the training prompt format.
    assert [m["role"] for m in generator.calls[0]] == ["system", "user"]
    assert "Question: How many rows?" in generator.calls[0][1]["content"]


@pytest.mark.anyio
async def test_unsafe_model_answer_is_never_returned():
    with pytest.raises(GuardrailViolation) as error:
        await service_with(FakeGenerator(answer="DROP TABLE t;")).generate_sql("Drop it", SCHEMA)
    assert error.value.code == "not_read_only"


@pytest.mark.anyio
async def test_bad_input_never_reaches_the_model():
    generator = FakeGenerator()
    with pytest.raises(GuardrailViolation):
        await service_with(generator).generate_sql("x" * 201, SCHEMA)
    assert generator.calls == []


@pytest.mark.anyio
async def test_slow_model_times_out():
    with pytest.raises(GenerationTimeout):
        await service_with(FakeGenerator(delay_s=1), timeout_s=0.01).generate_sql("q?", SCHEMA)


@pytest.mark.anyio
async def test_backend_errors_propagate():
    with pytest.raises(InferenceError):
        await service_with(FakeGenerator(error=InferenceError("down"))).generate_sql("q?", SCHEMA)
