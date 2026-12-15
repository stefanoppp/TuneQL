"""HTTP layer end to end (routing, validation, error format, headers) with a fake model."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from text2sql.config.settings import ServingSettings
from text2sql.inference_pipeline.api.app import create_app
from text2sql.inference_pipeline.generators.base import InferenceError
from text2sql.inference_pipeline.generators.fake import FakeGenerator

ROOT = Path(__file__).parents[3]
BODY = {"question": "How many rows?", "schema": "CREATE TABLE t (x INT);"}


def client_with(generator: FakeGenerator, **settings) -> TestClient:
    settings = ServingSettings(
        _env_file=None,
        inference_backend="fake",
        params_file=ROOT / "params.yaml",
        prompt_file=ROOT / "prompts" / "text2sql_v1.yaml",
        **settings,
    )
    return TestClient(create_app(settings, generator=generator), raise_server_exceptions=False)


def test_generate_returns_sql_and_metadata():
    generator = FakeGenerator(answer="SELECT COUNT(*) FROM t;", model_id="m@v1")
    with client_with(generator) as client:
        response = client.post("/v1/generate", json=BODY, headers={"X-Request-ID": "abc"})

    assert response.status_code == 200
    body = response.json()
    assert body["sql"] == "SELECT COUNT(*) FROM t;"
    assert (body["model"], body["prompt_version"]) == ("m@v1", "v1")
    assert set(body["usage"]) == {"prompt_tokens", "completion_tokens"}
    assert response.headers["X-Request-ID"] == "abc"


def test_unsafe_sql_is_rejected_with_a_stable_error_code():
    with client_with(FakeGenerator(answer="DROP TABLE t;")) as client:
        response = client.post("/v1/generate", json=BODY)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "not_read_only"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_too_long_question_is_rejected():
    with client_with(FakeGenerator(), max_question_chars=5) as client:
        response = client.post("/v1/generate", json=BODY)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "question_too_long"


@pytest.mark.parametrize("body", [{"question": "q?"}, BODY | {"extra": 1}, {}])
def test_malformed_body_uses_the_same_error_format(body):
    with client_with(FakeGenerator()) as client:
        response = client.post("/v1/generate", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


@pytest.mark.parametrize(
    ("generator", "settings", "status", "code"),
    [
        (FakeGenerator(delay_s=1), {"request_timeout_s": 0.01}, 504, "timeout"),
        (FakeGenerator(error=InferenceError("down")), {}, 503, "model_unavailable"),
        (FakeGenerator(error=RuntimeError("bug")), {}, 500, "internal_error"),
    ],
)
def test_backend_failures_map_to_http_errors(generator, settings, status, code):
    with client_with(generator, **settings) as client:
        response = client.post("/v1/generate", json=BODY)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_openapi_documents_the_contract():
    with client_with(FakeGenerator()) as client:
        paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/v1/generate"}
