"""FastAPI application factory (composition root).

The only place where settings, prompt, model backend and service are wired
together. Run with `make serve`, or:

    uvicorn text2sql.inference_pipeline.api.app:create_app --factory --port 8080

Tests call `create_app(settings, generator=FakeGenerator(...))`.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from text2sql import __version__
from text2sql.config.params import load_params
from text2sql.config.settings import ServingSettings
from text2sql.core.guardrails import InputLimits
from text2sql.core.prompt import load_prompt
from text2sql.inference_pipeline.api.errors import register_error_handlers
from text2sql.inference_pipeline.api.logging_config import configure_logging
from text2sql.inference_pipeline.api.middleware import RequestContextMiddleware
from text2sql.inference_pipeline.api.routes import sql
from text2sql.inference_pipeline.api.service import SQLService
from text2sql.inference_pipeline.generators.base import SQLGenerator
from text2sql.inference_pipeline.generators.factory import create_generator

logger = logging.getLogger(__name__)


def build_service(settings: ServingSettings, generator: SQLGenerator) -> SQLService:
    prompt_file = settings.prompt_file or load_params(settings.params_file)["train"]["prompt_file"]
    return SQLService(
        generator=generator,
        prompt=load_prompt(prompt_file),
        limits=InputLimits(settings.max_question_chars, settings.max_schema_chars),
        max_new_tokens=settings.max_new_tokens,
        timeout_s=settings.request_timeout_s,
    )


def create_app(
    settings: ServingSettings | None = None, generator: SQLGenerator | None = None
) -> FastAPI:
    settings = settings or ServingSettings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the model once, before the first request; release it on shutdown.
        backend = generator or create_generator(settings)
        app.state.sql_service = build_service(settings, backend)
        logger.info(
            "startup",
            extra={"backend": settings.inference_backend, "model": backend.model_id},
        )
        try:
            yield
        finally:
            await backend.aclose()

    app = FastAPI(
        title="TuneQL API",
        description="Natural language to read-only SQL, served by a LoRA fine-tuned LLM.",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    app.include_router(sql.router)
    return app
