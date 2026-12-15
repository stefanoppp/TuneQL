"""The vLLM client against a mocked HTTP server: no vLLM, no GPU."""

import json

import httpx2 as httpx
import pytest

from text2sql.inference_pipeline.generators.base import InferenceError
from text2sql.inference_pipeline.generators.vllm import VLLMGenerator

MESSAGES = [{"role": "user", "content": "How many rows?"}]


def generator_with(handler) -> VLLMGenerator:
    return VLLMGenerator(
        base_url="http://vllm:8000/v1/",
        model="text2sql",
        timeout_s=5,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.anyio
async def test_sends_a_greedy_chat_request_and_parses_the_answer():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "SELECT COUNT(*) FROM t;"}}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 7},
            },
        )

    generation = await generator_with(handler).generate(MESSAGES, max_new_tokens=64)

    assert seen["url"] == "http://vllm:8000/v1/chat/completions"
    assert seen["body"] == {
        "model": "text2sql",
        "messages": MESSAGES,
        "max_tokens": 64,
        "temperature": 0.0,
    }
    assert generation.text == "SELECT COUNT(*) FROM t;"
    assert (generation.prompt_tokens, generation.completion_tokens) == (42, 7)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [httpx.Response(500, text="boom"), httpx.Response(200, json={"unexpected": True})],
)
async def test_server_errors_and_bad_payloads_become_inference_errors(response):
    with pytest.raises(InferenceError):
        await generator_with(lambda request: response).generate(MESSAGES, 64)


@pytest.mark.anyio
async def test_network_timeouts_become_timeout_errors():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(TimeoutError):
        await generator_with(handler).generate(MESSAGES, 64)
