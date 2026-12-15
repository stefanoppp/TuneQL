"""HTTP contract (request and response bodies). Changes here are API changes: version them."""

from pydantic import BaseModel, ConfigDict, Field


class GenerateRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "question": "How many employees work in each department?",
                    "schema": "CREATE TABLE employees (id INT, name TEXT, department TEXT);",
                }
            ]
        },
    )

    question: str = Field(description="Question in natural language.")
    # `schema` shadows a BaseModel attribute, so the field gets another name in Python.
    db_schema: str = Field(alias="schema", description="CREATE TABLE statements of the database.")


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class GenerateResponse(BaseModel):
    sql: str = Field(description="A single read-only SQLite query.")
    model: str = Field(description="Model that answered (base model + adapter version).")
    prompt_version: str
    latency_ms: float = Field(description="Model generation time.")
    usage: Usage


class ErrorDetail(BaseModel):
    code: str = Field(description="Stable, machine-readable error code.")
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
