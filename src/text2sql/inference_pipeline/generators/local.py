"""In-process inference with transformers, for the API when no vLLM server is used.

Model loading lives in `text2sql.modeling`, shared with the training pipeline.
Needs a CUDA GPU.
"""

import asyncio

import torch

from text2sql.inference_pipeline.generators.base import Generation, InferenceError, Message
from text2sql.modeling import load_for_inference


@torch.no_grad()
def _generate_one(model, tokenizer, messages: list[Message], max_new_tokens: int) -> Generation:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    return Generation(
        text=tokenizer.decode(new_tokens, skip_special_tokens=True),
        prompt_tokens=int(inputs["input_ids"].shape[1]),
        completion_tokens=int(new_tokens.shape[0]),
    )


class LocalGenerator:
    """`SQLGenerator` backed by a model loaded in this process.

    One request at a time: the GPU is shared, and generation runs in a worker
    thread so the event loop keeps serving other requests (and timeouts) meanwhile.
    """

    def __init__(self, model_params: dict, adapter_dir: str | None, model_id: str):
        self._model, self._tokenizer = load_for_inference(model_params, adapter_dir)
        self._model_id = model_id
        self._lock = asyncio.Lock()

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate(self, messages: list[Message], max_new_tokens: int) -> Generation:
        async with self._lock:
            try:
                return await asyncio.to_thread(
                    _generate_one, self._model, self._tokenizer, messages, max_new_tokens
                )
            except torch.cuda.OutOfMemoryError as error:
                raise InferenceError("The GPU ran out of memory.") from error

    async def aclose(self) -> None:
        del self._model
        torch.cuda.empty_cache()
