"""Firebase Auth REST exchange and refresh, over httpx.MockTransport."""

import json
from urllib.parse import parse_qs

import httpx
import pytest

from sudohire_ui.firebase_auth import (
    REFRESH_URL,
    SIGN_IN_URL,
    FirebaseAuthClient,
    FirebaseAuthError,
    FirebaseSession,
    firebase_error_code,
)

NOW = 1_000_000.0


def make_client(handler) -> FirebaseAuthClient:
    return FirebaseAuthClient(
        "web-api-key", transport=httpx.MockTransport(handler), clock=lambda: NOW
    )


def test_sign_in_exchanges_google_id_token_for_firebase_session():
    seen = {}

    def handler(request):
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "localId": "uid-1",
                "email": "jane@example.com",
                "idToken": "fb-id",
                "refreshToken": "fb-refresh",
                "expiresIn": "3600",
            },
        )

    session = make_client(handler).sign_in_with_google("google-id-token", "http://localhost:8501/")

    request = seen["request"]
    assert str(request.url) == SIGN_IN_URL  # API key is not in the URL
    assert request.headers["X-Goog-Api-Key"] == "web-api-key"
    body = json.loads(request.content)
    assert body["postBody"] == "id_token=google-id-token&providerId=google.com"
    assert body["requestUri"] == "http://localhost:8501/"
    assert body["returnSecureToken"] is True
    assert session.uid == "uid-1"
    assert session.id_token == "fb-id"
    assert session.expires_at == NOW + 3600
    assert "fb-id" not in repr(session) and "fb-refresh" not in repr(session)


def test_expired_google_token_needs_reauth():
    def handler(request):
        return httpx.Response(
            400, json={"error": {"code": 400, "message": "INVALID_IDP_RESPONSE : expired jwt"}}
        )

    with pytest.raises(FirebaseAuthError) as caught:
        make_client(handler).sign_in_with_google("old", "http://localhost:8501/")
    assert caught.value.code == "INVALID_IDP_RESPONSE"
    assert caught.value.needs_reauth
    assert "expired jwt" not in str(caught.value)  # free-text detail is dropped


def test_refresh_only_when_close_to_expiry():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "user_id": "uid-1",
                "id_token": "fb-id-2",
                "refresh_token": "fb-refresh-2",
                "expires_in": "3600",
            },
        )

    client = make_client(handler)
    fresh = FirebaseSession("uid-1", "j@x.com", "fb-id", "fb-refresh", expires_at=NOW + 1800)
    assert client.ensure_fresh(fresh) is fresh
    assert calls == []

    stale = FirebaseSession("uid-1", "j@x.com", "fb-id", "fb-refresh", expires_at=NOW + 60)
    renewed = client.ensure_fresh(stale)
    assert renewed.id_token == "fb-id-2"
    assert renewed.email == "j@x.com"
    assert str(calls[0].url) == REFRESH_URL
    assert parse_qs(calls[0].content.decode()) == {
        "grant_type": ["refresh_token"],
        "refresh_token": ["fb-refresh"],
    }


def test_network_error_is_wrapped():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(FirebaseAuthError) as caught:
        make_client(handler).sign_in_with_google("t", "http://localhost:8501/")
    assert caught.value.code == "NETWORK_ERROR"
    assert not caught.value.needs_reauth


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"error": {"message": "TOKEN_EXPIRED"}}, "TOKEN_EXPIRED"),
        (
            {"error": {"message": "OPERATION_NOT_ALLOWED : Google disabled"}},
            "OPERATION_NOT_ALLOWED",
        ),
        ({"error": {"message": "something lower case"}}, "UNKNOWN"),
        ({"error": "nope"}, "UNKNOWN"),
        ([], "UNKNOWN"),
    ],
)
def test_firebase_error_code(body, code):
    assert firebase_error_code(body) == code
