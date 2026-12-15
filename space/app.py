"""TuneQL demo: ask a question about a SQLite schema, get SQL from the fine-tuned model.

Runs on a Hugging Face Space (Gradio SDK). Configured only through `DEMO_*`
environment variables (see settings.py); the `text2sql` package is added by
`make space`, which builds this folder from the TuneQL repository.
The LoRA adapter is merged into its base model, and the model is prompted with the
exact prompt file published next to the adapter.
"""

import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
from demo import answer
from huggingface_hub import snapshot_download
from peft import PeftModel
from settings import DemoSettings, base_model_params

from text2sql.core.guardrails import InputLimits
from text2sql.core.prompt import load_prompt
from text2sql.modeling import generate_batch, load_base_model, load_tokenizer

try:  # ZeroGPU hardware: borrow a GPU per call. A no-op on CPU Spaces.
    import spaces

    gpu = spaces.GPU(duration=60)
except ImportError:  # running outside a Space

    def gpu(function):
        return function


HERE = Path(__file__).parent
SETTINGS = DemoSettings()
EXAMPLES = json.loads((HERE / "examples.json").read_text())
LIMITS = InputLimits(SETTINGS.max_question_chars, SETTINGS.max_schema_chars)

ON_GPU = bool(os.environ.get("SPACES_ZERO_GPU")) or torch.cuda.is_available()
DEVICE = "cuda" if ON_GPU else "cpu"

adapter_dir = Path(snapshot_download(SETTINGS.adapter_repo, revision=SETTINGS.adapter_revision))
(prompt_file,) = adapter_dir.glob("*.yaml")  # the prompt the adapter was trained with
PROMPT = load_prompt(prompt_file)

# bfloat16 is slow on CPU: use float32 there (~6 GB of RAM for a 1.5B model).
MODEL_PARAMS = base_model_params(SETTINGS, adapter_dir, "bfloat16" if ON_GPU else "float32")
tokenizer = load_tokenizer(MODEL_PARAMS)
model = load_base_model(MODEL_PARAMS)
# Load and merge on the CPU: on ZeroGPU no GPU is attached while the app starts, and
# PEFT would otherwise load the adapter straight to CUDA. `.to("cuda")` is deferred
# by ZeroGPU until a @spaces.GPU call borrows a device.
adapter = PeftModel.from_pretrained(model, adapter_dir, torch_device="cpu")
model = adapter.merge_and_unload().to(DEVICE).eval()


@gpu
def generate(messages):
    return generate_batch(model, tokenizer, [messages], 1, SETTINGS.max_new_tokens)[0]


def run(question: str, schema: str, data: str):
    result = answer(question, schema, data, prompt=PROMPT, limits=LIMITS, generate=generate)
    table = pd.DataFrame(result.rows, columns=result.columns or None)
    return result.sql, result.status, table


DESCRIPTION = f"""\
# TuneQL: text-to-SQL

Ask a question in English about a SQLite schema. The model is
[{MODEL_PARAMS["name"]}](https://huggingface.co/{MODEL_PARAMS["name"]}) fine-tuned with LoRA
([adapter `{SETTINGS.adapter_repo}` @ `{SETTINGS.adapter_revision}`](https://huggingface.co/{SETTINGS.adapter_repo})),
prompt `{PROMPT.version}`.

Every answer goes through the same guardrails as the TuneQL API: input length limits and a
read-only SQL policy (one `SELECT`, parsed with sqlglot). The SQL then runs on a throwaway
in-memory SQLite database built from your schema and sample rows.
{"" if ON_GPU else "Running on CPU: expect 10 to 30 seconds per answer."}
"""

with gr.Blocks(title="TuneQL") as app:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            question = gr.Textbox(label="Question", max_length=LIMITS.max_question_chars)
            schema = gr.Code(label="Schema (CREATE TABLE statements)", language="sql")
            data = gr.Code(label="Sample rows (INSERT ... VALUES, optional)", language="sql")
            submit = gr.Button("Generate SQL", variant="primary")
        with gr.Column():
            sql = gr.Code(label="Generated SQL", language="sql", interactive=False)
            status = gr.Markdown()
            rows = gr.Dataframe(label="Result", interactive=False)
    gr.Examples(
        examples=[[e["question"], e["schema"], e["data"]] for e in EXAMPLES],
        inputs=[question, schema, data],
    )
    submit.click(run, inputs=[question, schema, data], outputs=[sql, status, rows])

if __name__ == "__main__":
    app.queue(max_size=16).launch()
