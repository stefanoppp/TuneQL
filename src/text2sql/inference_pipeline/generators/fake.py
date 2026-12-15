"""`SQLGenerator` with canned answers: tests, CI and API demos without a GPU."""

import asyncio

from text2sql.inference_pipeline.generators.base import Generation, Message


class FakeGenerator:
    def __init__(
        self,
        answer: str = "SELECT 1;",
        delay_s: float = 0.0,
        error: Exception | None = None,
        model_id: str = "fake",
    ):
        self.answer, self.delay_s, self.error = answer, delay_s, error
        self._model_id = model_id
        self.calls: list[list[Message]] = []  # lets tests check what the model received

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate(self, messages: list[Message], max_new_tokens: int) -> Generation:
        self.calls.append(messages)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error:
            raise self.error
        words = sum(len(m["content"].split()) for m in messages)
        return Generation(
            self.answer, prompt_tokens=words, completion_tokens=len(self.answer.split())
        )

    async def aclose(self) -> None:
        pass
