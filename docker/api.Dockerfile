# TuneQL API image: FastAPI + guardrails, talking to a vLLM server over HTTP.
# Installs only the project's runtime dependencies (no torch, no training stack):
# the `ml` and `dev` dependency groups are skipped.
#
# Build: docker compose build api   (or: docker build -f docker/api.Dockerfile .)

# --- Build stage: resolve the locked dependencies into a virtual environment ---
FROM python:3.12-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first: this layer is reused until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# Then the package itself, installed as a regular (non-editable) wheel.
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

# --- Runtime stage: the virtual environment and the files the API reads ---
FROM python:3.12-slim-trixie

RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
# params.yaml names the prompt file used in training; the API must use the same one.
COPY params.yaml ./
COPY prompts ./prompts

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    API_INFERENCE_BACKEND=vllm

USER app
EXPOSE 8080

CMD ["uvicorn", "text2sql.inference_pipeline.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
