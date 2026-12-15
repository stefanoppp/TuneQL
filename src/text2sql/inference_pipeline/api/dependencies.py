"""FastAPI dependencies: how routes get their collaborators.

Everything is built once at startup (see `app.py`) and kept in `app.state`;
routes ask for it here, and tests replace it through `create_app(...)`.
"""

from typing import Annotated

from fastapi import Depends, Request

from text2sql.inference_pipeline.api.service import SQLService


def get_sql_service(request: Request) -> SQLService:
    return request.app.state.sql_service


SQLServiceDep = Annotated[SQLService, Depends(get_sql_service)]
