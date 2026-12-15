"""Turn a (schema, question) pair into chat messages.

Training and the API both call `build_messages`, so the model sees exactly the
same prompt format in production as it saw during fine-tuning.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

Message = dict[str, str]  # {"role": ..., "content": ...}


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user_template: str


def load_prompt(path: str | Path) -> Prompt:
    with open(path) as f:
        return Prompt(**yaml.safe_load(f))


def build_messages(
    prompt: Prompt, schema: str, question: str, sql: str | None = None
) -> list[Message]:
    """Build a one-turn conversation.

    Pass `sql` when building a training example: it becomes the assistant answer
    the model learns to produce. Leave it out at inference time.
    """
    messages = [
        {"role": "system", "content": prompt.system},
        {"role": "user", "content": prompt.user_template.format(schema=schema, question=question)},
    ]
    if sql is not None:
        messages.append({"role": "assistant", "content": sql})
    return messages


def build_training_example(prompt: Prompt, record: dict) -> dict:
    """Split one conversation into prompt and completion.

    With this format TRL computes the loss on the completion (the SQL) only.
    """
    messages = build_messages(prompt, record["schema"], record["question"], record["sql"])
    return {"prompt": messages[:-1], "completion": messages[-1:]}
