"""Demo settings, read from environment variables (prefix `DEMO_`).

On a Hugging Face Space they are the Space "Variables" (Settings -> Variables and
secrets): `make space` sets them, and anyone who duplicates the Space can point it at
another adapter without touching code. Locally they can come from `.env`.

Only `DEMO_ADAPTER_REPO` is required: the base model defaults to the one named in
the adapter's own `adapter_config.json`.
"""

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DemoSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DEMO_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    # Which model answers.
    adapter_repo: str  # Hub repo with the LoRA adapter and its prompt file
    adapter_revision: str = "main"  # pin a release tag (v1, v2, ...) in production
    base_model: str | None = None  # default: base_model_name_or_path of the adapter
    base_model_revision: str | None = None  # pin the commit the adapter was trained on

    # Guardrails (same defaults as the API).
    max_question_chars: int = Field(default=500, gt=0)
    max_schema_chars: int = Field(default=8_000, gt=0)
    max_new_tokens: int = Field(default=256, gt=0, le=1_024)


def base_model_params(settings: DemoSettings, adapter_dir: Path, dtype: str) -> dict:
    """The `model` section `text2sql.modeling` expects, as params.yaml would give it."""
    name = settings.base_model
    if name is None:
        adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
        name = adapter_config["base_model_name_or_path"]
    return {"name": name, "revision": settings.base_model_revision, "dtype": dtype}
