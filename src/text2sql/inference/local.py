"""In-process inference with transformers: base model, optionally with a LoRA adapter.

Used by offline evaluation (`generate_batch`) and by the API when no vLLM server
is available (`LocalGenerator`). Needs a CUDA GPU.
"""

import asyncio

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from text2sql.inference.base import Generation, InferenceError, Message


def load_model(model_params: dict, adapter_dir: str | None = None):
    name, revision = model_params["name"], model_params["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    tokenizer.padding_side = "left"  # decoder-only models generate from the right edge
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter_dir:
        # Fold the LoRA matrices into the base weights: same output, faster generation.
        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model.eval(), tokenizer


@torch.no_grad()
def generate_batch(
    model, tokenizer, conversations: list[list[Message]], batch_size: int, max_new_tokens: int
) -> list[str]:
    """Greedy-decode one answer per conversation, `batch_size` conversations at a time."""
    outputs = []
    for start in range(0, len(conversations), batch_size):
        texts = [
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for messages in conversations[start : start + batch_size]
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(model.device)
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        outputs += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return outputs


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
        self._model, self._tokenizer = load_model(model_params, adapter_dir)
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
