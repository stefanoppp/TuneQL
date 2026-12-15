"""Map domain errors to HTTP responses, in one place and with one error format.

GuardrailViolation  422  the request or the generated SQL broke the policy
request validation  422  malformed body
GenerationTimeout   504  the model took too long
InferenceError      503  the model backend failed or is unreachable
anything else       500  logged with its traceback, details hidden from the client
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from text2sql.core.guardrails import GuardrailViolation
from text2sql.inference_pipeline.api.schemas import ErrorDetail, ErrorResponse
from text2sql.inference_pipeline.api.service import GenerationTimeout
from text2sql.inference_pipeline.generators.base import InferenceError

logger = logging.getLogger(__name__)


def _context(request: Request) -> dict:
    return {"request_id": getattr(request.state, "request_id", None)}


def error_response(request: Request, status: int, code: str, message: str) -> JSONResponse:
    request_id = _context(request)["request_id"]
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(status_code=status, content=body.model_dump())


async def _guardrail(request: Request, error: GuardrailViolation) -> JSONResponse:
    logger.warning("guardrail_rejected", extra=_context(request) | {"code": error.code})
    return error_response(request, 422, error.code, str(error))


async def _validation(request: Request, error: RequestValidationError) -> JSONResponse:
    fields = ", ".join(".".join(str(p) for p in e["loc"][1:]) or "body" for e in error.errors())
    return error_response(request, 422, "invalid_request", f"Invalid or missing fields: {fields}")


async def _timeout(request: Request, error: GenerationTimeout) -> JSONResponse:
    logger.error("generation_timeout", extra=_context(request))
    return error_response(request, 504, "timeout", str(error))


async def _inference(request: Request, error: InferenceError) -> JSONResponse:
    logger.error("inference_failed", extra=_context(request) | {"detail": str(error)})
    return error_response(request, 503, "model_unavailable", "The model is not available.")


async def _unexpected(request: Request, error: Exception) -> JSONResponse:
    logger.exception("unhandled_error", extra=_context(request))
    return error_response(request, 500, "internal_error", "Internal server error.")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GuardrailViolation, _guardrail)
    app.add_exception_handler(RequestValidationError, _validation)
    app.add_exception_handler(GenerationTimeout, _timeout)
    app.add_exception_handler(InferenceError, _inference)
    app.add_exception_handler(Exception, _unexpected)
