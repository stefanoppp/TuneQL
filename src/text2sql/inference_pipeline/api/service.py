"""Application layer: question + schema in, validated SQL out.

Knows the use case (prompt -> model -> guardrails) but nothing about HTTP, so it
can be reused from a CLI, a batch job or a queue worker. Routes stay thin.
"""

import asyncio
import time
from dataclasses import dataclass

from text2sql.core.guardrails import InputLimits, check_input, check_read_only
from text2sql.core.output import extract_sql
from text2sql.core.prompt import Prompt, build_messages
from text2sql.inference_pipeline.generators.base import SQLGenerator


class GenerationTimeout(TimeoutError):
    """The model did not answer within the request timeout."""


@dataclass(frozen=True)
class SQLResult:
    sql: str
    model_id: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class SQLService:
    def __init__(
        self,
        generator: SQLGenerator,
        prompt: Prompt,
        limits: InputLimits,
        max_new_tokens: int,
        timeout_s: float,
    ):
        self._generator = generator
        self._prompt = prompt
        self._limits = limits
        self._max_new_tokens = max_new_tokens
        self._timeout_s = timeout_s

    async def generate_sql(self, question: str, schema: str) -> SQLResult:
        """Raises GuardrailViolation, GenerationTimeout or InferenceError."""
        check_input(question, schema, self._limits)
        messages = build_messages(self._prompt, schema.strip(), question.strip())

        start = time.perf_counter()
        try:
            generation = await asyncio.wait_for(
                self._generator.generate(messages, self._max_new_tokens), self._timeout_s
            )
        except TimeoutError as error:
            raise GenerationTimeout(
                f"The model did not answer within {self._timeout_s:g} s."
            ) from error
        latency_ms = (time.perf_counter() - start) * 1000

        sql = extract_sql(generation.text)
        check_read_only(sql)
        return SQLResult(
            sql=sql,
            model_id=self._generator.model_id,
            prompt_version=self._prompt.version,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            latency_ms=round(latency_ms, 1),
        )
