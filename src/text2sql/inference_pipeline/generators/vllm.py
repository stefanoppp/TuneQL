"""`SQLGenerator` backed by a vLLM server, through its OpenAI-compatible API.

vLLM applies the model's own chat template, the same one used in training, so
sending chat messages here gives the same prompt as in evaluation.

Cloud equivalents: SageMaker endpoints (LMI container with vLLM) and Vertex AI
endpoints (vLLM serving container) expose the same kind of API.
"""

import httpx2 as httpx

from text2sql.inference_pipeline.generators.base import Generation, InferenceError, Message


class VLLMGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,  # tests inject a mock here
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers, transport=transport
        )
        self._model = model

    @property
    def model_id(self) -> str:
        return self._model

    async def generate(self, messages: list[Message], max_new_tokens: int) -> Generation:
        payload = {
            "model": self._model,  # with multi-LoRA, the adapter name selects the version
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,  # greedy decoding, as in evaluation
        }
        try:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
            return Generation(
                text=body["choices"][0]["message"]["content"] or "",
                prompt_tokens=body["usage"]["prompt_tokens"],
                completion_tokens=body["usage"]["completion_tokens"],
            )
        except httpx.TimeoutException as error:
            raise TimeoutError("The vLLM server did not answer in time.") from error
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise InferenceError(f"vLLM request failed: {error}") from error

    async def aclose(self) -> None:
        await self._client.aclose()
