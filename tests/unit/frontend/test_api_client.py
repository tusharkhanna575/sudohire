"""Frontend API client: headers, multipart body and error mapping, over httpx.MockTransport."""

import httpx
import pytest

from sudohire_ui.api_client import ApiError, SudohireApiClient, VertexAccess

PDF = b"%PDF-1.7 fake"
JD = "Python developer with AWS Lambda and FastAPI experience. " * 3


def make_client(handler) -> SudohireApiClient:
    return SudohireApiClient("http://api.test/", transport=httpx.MockTransport(handler))


def ok_analysis(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"success": True, "job_fit": {"estimate": 70}})


def test_bedrock_analysis_sends_firebase_token_and_no_google_headers():
    seen = {}

    def handler(request):
        seen["request"] = request
        return ok_analysis(request)

    result = make_client(handler).analyze(
        "fb-token", resume_bytes=PDF, filename="cv.pdf", job_description=JD, provider="bedrock"
    )

    request = seen["request"]
    assert result["job_fit"]["estimate"] == 70
    assert request.url.path == "/api/v1/analysis"
    assert request.headers["Authorization"] == "Bearer fb-token"
    assert "X-Google-Access-Token" not in request.headers
    body = request.read()
    assert b'name="provider"\r\n\r\nbedrock' in body
    assert b'filename="cv.pdf"' in body
    assert b"Content-Type: application/pdf" in body


def test_vertex_analysis_sends_google_token_project_and_region():
    seen = {}

    def handler(request):
        seen["headers"] = request.headers
        return ok_analysis(request)

    vertex = VertexAccess("ya29.google", "my-project-123", "europe-west4")
    make_client(handler).analyze(
        "fb-token",
        resume_bytes=PDF,
        filename="cv.pdf",
        job_description=JD,
        provider="vertex_ai",
        vertex=vertex,
    )

    headers = seen["headers"]
    assert headers["Authorization"] == "Bearer fb-token"
    assert headers["X-Google-Access-Token"] == "ya29.google"
    assert headers["X-Vertex-Project"] == "my-project-123"
    assert headers["X-Vertex-Location"] == "europe-west4"
    assert "ya29.google" not in repr(vertex)


def test_vertex_without_credentials_is_refused_before_any_request():
    client = make_client(lambda r: pytest.fail("no request expected"))
    with pytest.raises(ValueError):
        client.analyze(
            "fb", resume_bytes=PDF, filename="cv.pdf", job_description=JD, provider="vertex_ai"
        )
    with pytest.raises(ValueError):
        client.analyze(
            "fb", resume_bytes=PDF, filename="cv.pdf", job_description=JD, provider="openai"
        )


def test_google_token_error_is_mapped():
    def handler(request):
        return httpx.Response(
            401,
            json={"success": False, "error": "GOOGLE_TOKEN_INVALID", "message": "Sign in again"},
            headers={"WWW-Authenticate": 'Bearer realm="google-vertex-ai", error="invalid_token"'},
        )

    with pytest.raises(ApiError) as caught:
        make_client(handler).analyze(
            "fb", resume_bytes=PDF, filename="cv.pdf", job_description=JD, provider="bedrock"
        )
    assert caught.value.code == "GOOGLE_TOKEN_INVALID"
    assert caught.value.status == 401
    assert not caught.value.firebase_auth_failed


def test_firebase_401_is_flagged_by_its_realm():
    def handler(request):
        return httpx.Response(
            401,
            json={"success": False, "error": "HTTP_ERROR", "message": "Token expired"},
            headers={"WWW-Authenticate": 'Bearer realm="sudohire", error="invalid_token"'},
        )

    with pytest.raises(ApiError) as caught:
        make_client(handler).health()
    assert caught.value.firebase_auth_failed


def test_rate_limit_keeps_retry_after():
    def handler(request):
        return httpx.Response(
            429,
            json={"error": "PROVIDER_RATE_LIMITED", "message": "Slow down", "retryable": True},
            headers={"Retry-After": "7"},
        )

    with pytest.raises(ApiError) as caught:
        make_client(handler).health()
    assert caught.value.retryable
    assert caught.value.retry_after == 7


def test_network_and_timeout_errors_do_not_leak_the_url():
    def unreachable(request):
        raise httpx.ConnectError("connect failed to http://api.test/secret-path")

    def slow(request):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(ApiError) as caught:
        make_client(unreachable).health()
    assert caught.value.code == "NETWORK_ERROR"
    assert "api.test" not in str(caught.value)

    with pytest.raises(ApiError) as caught:
        make_client(slow).health()
    assert caught.value.code == "TIMEOUT"


def test_non_json_success_is_a_bad_response():
    with pytest.raises(ApiError) as caught:
        make_client(lambda r: httpx.Response(200, text="<html>")).health()
    assert caught.value.code == "BAD_RESPONSE"


def test_providers_and_vertex_setup():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path.endswith("/providers"):
            return httpx.Response(200, json={"providers": ["vertex_ai"], "default": "vertex_ai"})
        return httpx.Response(
            200,
            json={
                "project_id": "my-project-1",
                "location": "global",
                "token_expires_in": 3500,
                "projects": [
                    {"project_id": "my-project-1", "display_name": "Mine", "status": "ready"},
                    {
                        "project_id": "other-1",
                        "display_name": "Other",
                        "status": "api_disabled",
                        "fix_url": "https://evil.example/phish",
                    },
                ],
                "problem": None,
            },
        )

    client = make_client(handler)
    assert client.providers("fb") == (["vertex_ai"], "vertex_ai")
    setup = client.setup_vertex("fb", "ya29.google")

    request = calls[1]
    assert request.method == "POST"
    assert request.url.path == "/api/v1/providers/vertex_ai/setup"
    assert request.headers["Authorization"] == "Bearer fb"
    assert request.headers["X-Google-Access-Token"] == "ya29.google"
    assert setup.project_id == "my-project-1"
    assert [p.project_id for p in setup.ready_projects] == ["my-project-1"]
    assert setup.projects[1].fix_url is None  # only console.cloud.google.com links survive


@pytest.mark.parametrize(
    "body",
    [{"providers": []}, {"providers": ["openai"], "default": "openai"}, {"default": "bedrock"}],
)
def test_bad_providers_answer(body):
    with pytest.raises(ApiError) as caught:
        make_client(lambda r: httpx.Response(200, json=body)).providers("fb")
    assert caught.value.code == "BAD_RESPONSE"


@pytest.mark.parametrize(
    "change",
    [{"project_id": "Bad`id"}, {"location": "us central"}, {"projects": [{"project_id": "x"}]}],
)
def test_vertex_setup_with_malformed_ids_is_refused(change):
    body = {"project_id": None, "location": "global", "token_expires_in": 10, "projects": []}
    body.update(change)
    with pytest.raises(ApiError) as caught:
        make_client(lambda r: httpx.Response(200, json=body)).setup_vertex("fb", "ya29")
    assert caught.value.code == "BAD_RESPONSE"
