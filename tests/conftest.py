import os
from pathlib import Path

import pytest

# Importing zenml creates its config folder; keep it inside the project, as the Makefile does.
os.environ.setdefault("ZENML_CONFIG_PATH", str(Path(__file__).parents[1] / ".cache" / "zenml"))
os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")


@pytest.fixture
def anyio_backend():
    """Async tests (marked `anyio`) run on asyncio, like uvicorn."""
    return "asyncio"
