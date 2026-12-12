"""Load the base model (optionally with a LoRA adapter) and generate SQL in batches."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from text2sql.prompt import Prompt, build_messages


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
def generate_sql(model, tokenizer, prompt: Prompt, records, batch_size: int, max_new_tokens: int):
    outputs = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                build_messages(prompt, r["schema"], r["question"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(model.device)
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        outputs += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return outputs
