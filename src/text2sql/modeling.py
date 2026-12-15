"""The only module that loads a base model. Shared by the training and inference pipelines.

Everything model-specific (which model, which revision, which dtype) comes from the
`model` section of params.yaml, so swapping the base model never touches code.
Needs torch: the API image never imports this module unless the local backend is used.
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from text2sql.core.prompt import Message


def load_tokenizer(model_params: dict):
    return AutoTokenizer.from_pretrained(model_params["name"], revision=model_params["revision"])


def load_base_model(model_params: dict, device_map: str | None = None):
    """The frozen base model, in the dtype set in params.yaml (bfloat16 by default)."""
    return AutoModelForCausalLM.from_pretrained(
        model_params["name"],
        revision=model_params["revision"],
        dtype=getattr(torch, model_params.get("dtype", "bfloat16")),
        device_map=device_map,
    )


def load_for_inference(model_params: dict, adapter_dir: str | None = None):
    """Base model on the GPU, with the LoRA adapter merged in if one is given."""
    tokenizer = load_tokenizer(model_params)
    tokenizer.padding_side = "left"  # decoder-only models generate from the right edge
    model = load_base_model(model_params, device_map="cuda")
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
