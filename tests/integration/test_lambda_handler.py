"""lambda_handler: API Gateway REST (v1) events through Mangum into the real FastAPI app.

This is the path a deployed request takes: API Gateway proxy event ->
Mangum -> FastAPI. The resume upload is sent the way API Gateway sends a
binary media type: base64-encoded with isBase64Encoded=true.
"""

import base64
import json
import uuid

import pytest
from pdfs import SAMPLE_RESUME_TEXT, build_pdf

import lambda_handler


class _Context:
    function_name = "sudohire-api"
    aws_request_id = "test-request"

    @staticmethod
    def get_remaining_time_in_millis():
        return 28_000


def _event(method: str, path: str, *, headers=None, body=None, is_base64=False) -> dict:
    headers = {"Host": "abc123.execute-api.us-east-1.amazonaws.com", **(headers or {})}
    return {
        "resource": "/{proxy+}",
        "path": path,
        "httpMethod": method,
        "headers": headers,
        "multiValueHeaders": {k: [v] for k, v in headers.items()},
        "queryStringParameters": None,
        "multiValueQueryStringParameters": None,
        "pathParameters": {"proxy": path.lstrip("/")},
        "stageVariables": None,
        "requestContext": {
            "resourcePath": "/{proxy+}",
            "httpMethod": method,
            "path": f"/dev{path}",
            "stage": "dev",
            "requestId": "req-1",
            "identity": {"sourceIp": "203.0.113.10"},
        },
        "body": body,
        "isBase64Encoded": is_base64,
    }


def _multipart_pdf(pdf: bytes) -> tuple[str, bytes]:
    boundary = uuid.uuid4().hex
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="resume.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + pdf
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return f"multipart/form-data; boundary={boundary}", body


def test_health_through_api_gateway_event():
    response = lambda_handler.handler(_event("GET", "/api/v1/health"), _Context())
    assert response["statusCode"] == 200
    assert json.loads(response["body"])["status"] == "healthy"


def test_unknown_path_is_a_json_404():
    response = lambda_handler.handler(_event("GET", "/nope"), _Context())
    assert response["statusCode"] == 404


@pytest.mark.real_auth
def test_protected_route_requires_a_token():
    response = lambda_handler.handler(_event("POST", "/api/v1/analysis"), _Context())
    assert response["statusCode"] == 401


def test_base64_multipart_upload_reaches_the_app():
    content_type, body = _multipart_pdf(build_pdf([SAMPLE_RESUME_TEXT]))
    event = _event(
        "POST",
        "/api/v1/resumes/extract",
        headers={"Content-Type": content_type},
        body=base64.b64encode(body).decode(),
        is_base64=True,
    )

    response = lambda_handler.handler(event, _Context())

    assert response["statusCode"] == 200, response["body"]
    assert "FastAPI" in json.loads(response["body"])["extracted_text"]
