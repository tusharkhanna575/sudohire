"""Frontend API client: headers, multipart body and error mapping, over httpx.MockTransport."""

import json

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


def test_oauth_start_and_callback_round_trip():
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/start"):
            return httpx.Response(
                200,
                json={
                    "authorization_url": "https://accounts.google.com/o/oauth2/v2/auth?x=1",
                    "state": "signed-state",
                    "code_verifier": "v" * 64,
                    "expires_in": 600,
                },
            )
        return httpx.Response(
            200,
            json={
                "access_token": "ya29.x",
                "token_type": "Bearer",
                "expires_in": 3599,
                "scope": "https://www.googleapis.com/auth/aiplatform",
            },
        )

    client = make_client(handler)
    started = client.start_google_oauth("fb", "http://localhost:8501/")
    token = client.finish_google_oauth(
        "fb",
        state=started.state,
        code_verifier=started.code_verifier,
        redirect_uri="http://localhost:8501/",
        code="4/code",
    )

    assert calls[0] == ("/api/v1/auth/google/start", {"redirect_uri": "http://localhost:8501/"})
    assert calls[1][1] == {
        "state": "signed-state",
        "code_verifier": "v" * 64,
        "redirect_uri": "http://localhost:8501/",
        "code": "4/code",
    }
    assert token.access_token == "ya29.x"
    assert token.expires_in == 3599
    assert "v" * 64 not in repr(started)
    assert "ya29.x" not in repr(token)


def test_oauth_callback_needs_exactly_one_of_code_and_error():
    client = make_client(lambda r: pytest.fail("no request expected"))
    with pytest.raises(ValueError):
        client.finish_google_oauth("fb", state="s", code_verifier="v", redirect_uri="u")
    with pytest.raises(ValueError):
        client.finish_google_oauth(
            "fb", state="s", code_verifier="v", redirect_uri="u", code="c", error="access_denied"
        )
