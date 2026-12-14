"""Serving settings, read from environment variables (prefix `API_`) or `.env`.

Pipeline parameters live in params.yaml (`params.py`); these only describe how
the API runs, so the same image can be configured per environment (local,
Docker Compose, cloud) without rebuilding it.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServingSettings(BaseSettings):
    # env_ignore_empty: a blank `API_ADAPTER_DIR=` in .env means "use the default".
    model_config = SettingsConfigDict(
        env_prefix="API_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    # Which model answers.
    inference_backend: Literal["local", "vllm", "fake"] = "local"
    profile: Literal["smoke", "full"] = "smoke"  # which adapter the local backend loads
    adapter_dir: Path | None = None  # default: models/<profile>/adapter
    params_file: Path = Path("params.yaml")  # base model + prompt version used in training
    prompt_file: Path | None = None  # default: the one in params.yaml (must match training)
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = "text2sql"  # LoRA adapter name registered in vLLM
    vllm_api_key: str | None = None

    # Guardrails.
    max_question_chars: int = Field(default=500, gt=0)
    max_schema_chars: int = Field(default=8_000, gt=0)
    max_new_tokens: int = Field(default=256, gt=0, le=1_024)
    request_timeout_s: float = Field(default=30.0, gt=0)

    log_level: str = "INFO"
