"""Text-to-SQL endpoints. Thin: parse the request, call the service, shape the response."""

from fastapi import APIRouter

from text2sql.inference_pipeline.api.dependencies import SQLServiceDep
from text2sql.inference_pipeline.api.schemas import (
    ErrorResponse,
    GenerateRequest,
    GenerateResponse,
    Usage,
)

router = APIRouter(prefix="/v1", tags=["text-to-sql"])


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Translate a question into a read-only SQLite query",
    responses={
        422: {"model": ErrorResponse, "description": "Invalid input or unsafe SQL"},
        503: {"model": ErrorResponse, "description": "Model backend unavailable"},
        504: {"model": ErrorResponse, "description": "Model timed out"},
    },
)
async def generate(body: GenerateRequest, service: SQLServiceDep) -> GenerateResponse:
    result = await service.generate_sql(body.question, body.db_schema)
    return GenerateResponse(
        sql=result.sql,
        model=result.model_id,
        prompt_version=result.prompt_version,
        latency_ms=result.latency_ms,
        usage=Usage(prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens),
    )
