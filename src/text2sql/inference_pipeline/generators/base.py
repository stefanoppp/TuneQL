"""The inference port: what the rest of the code needs from a model, nothing more.

Backends (adapters) implement `SQLGenerator`:
    local   transformers in the same process (development without Docker)
    vllm    HTTP client for a vLLM server (OpenAI-compatible API)
    fake    canned answers (tests and CI, no GPU)

Callers depend on this protocol only, so swapping vLLM for a SageMaker or
Vertex AI endpoint means writing one more adapter, not touching the API.
"""

from dataclasses import dataclass
from typing import Protocol

from text2sql.core.prompt import Message

__all__ = ["Generation", "InferenceError", "Message", "SQLGenerator"]


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int


class InferenceError(RuntimeError):
    """The backend failed or is unreachable (not the caller's fault)."""


class SQLGenerator(Protocol):
    @property
    def model_id(self) -> str:
        """Which model answers: base model plus adapter version, for lineage."""
        ...

    async def generate(self, messages: list[Message], max_new_tokens: int) -> Generation:
        """Greedy-decode an answer to a chat conversation."""
        ...

    async def aclose(self) -> None:
        """Release connections, GPU memory, etc."""
        ...
