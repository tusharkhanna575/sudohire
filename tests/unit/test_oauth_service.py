"""GoogleOAuthService against FakeGoogle: PKCE, state, code exchange, token checks.

No network: FakeGoogle answers Google's token and tokeninfo endpoints on an
httpx.MockTransport.
"""

import logging
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fake_google_oauth import REDIRECT_URI, STATE_SECRET, FakeGoogle, oauth_settings
from pydantic import SecretStr

from core.config import CLOUD_PLATFORM_SCOPE, VERTEX_AI_SCOPE
from services.oauth_service import (
    AUTHORIZATION_ENDPOINT,
    InvalidAccessTokenError,
    OAuthAccessDeniedError,
    OAuthAuthorizationError,
    OAuthGrantError,
    OAuthNotConfiguredError,
    OAuthRedirectError,
    OAuthScopeError,
    OAuthStateError,
    OAuthUnavailableError,
    OAuthVerifierError,
    StateClaims,
    code_challenge,
    generate_code_verifier,
    sign_state,
    verify_state,
)

UID = "firebase-uid-1"
SECRET = SecretStr(STATE_SECRET)


@pytest.fixture
def google():
    return FakeGoogle()


@pytest.fixture
def service(google):
    return google.service()


def query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}


def start_and_consent(google, service, uid=UID, **authorize_kwargs):
    started = service.start(uid, REDIRECT_URI)
    code = google.authorize(started.authorization_url, **authorize_kwargs)
    return started, code


def exchange(service, started, code, **overrides):
    args = {
        "uid": UID,
        "code": code,
        "state": started.state,
        "code_verifier": started.code_verifier.get_secret_value(),
        "redirect_uri": REDIRECT_URI,
    }
    args.update(overrides)
    return service.exchange(**args)


# --- PKCE ---


def test_code_challenge_matches_rfc7636_example():
    # RFC 7636 Appendix B.
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    assert code_challenge(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_code_verifier_is_random_and_in_rfc_length():
    first, second = generate_code_verifier(), generate_code_verifier()
    assert first != second
    assert 43 <= len(first) <= 128


# --- State ---


def claims(**overrides):
    values = {
        "uid": UID,
        "redirect_uri": REDIRECT_URI,
        "verifier_hash": "abc",
        "expires_at": int(time.time()) + 600,
    }
    values.update(overrides)
    return StateClaims(**values)


def test_state_round_trip():
    state = sign_state(claims(), SECRET)
    assert verify_state(state, SECRET).uid == UID


def test_each_state_is_unique():
    assert sign_state(claims(), SECRET) != sign_state(claims(), SECRET)


@pytest.mark.parametrize(
    "mangle",
    [
        lambda s: s + "x",
        lambda s: "x" + s,
        lambda s: s.split(".")[0],
        lambda s: "",
        lambda s: "not-a-state",
        lambda s: "é." + s.split(".")[1],
    ],
)
def test_tampered_state_is_rejected(mangle):
    state = sign_state(claims(), SECRET)
    with pytest.raises(OAuthStateError):
        verify_state(mangle(state), SECRET)


def test_state_signed_with_another_secret_is_rejected():
    state = sign_state(claims(), SecretStr("o" * 48))
    with pytest.raises(OAuthStateError):
        verify_state(state, SECRET)


def test_expired_state_is_rejected():
    state = sign_state(claims(expires_at=int(time.time()) - 1), SECRET)
    with pytest.raises(OAuthStateError) as exc:
        verify_state(state, SECRET)
    assert exc.value.reason == "expired"


# --- start ---


def test_start_builds_pkce_authorization_url(service):
    started = service.start(UID, REDIRECT_URI)
    assert started.authorization_url.startswith(AUTHORIZATION_ENDPOINT + "?")
    params = query(started.authorization_url)
    assert params["response_type"] == "code"
    assert params["redirect_uri"] == REDIRECT_URI
    assert params["scope"] == VERTEX_AI_SCOPE
    assert params["state"] == started.state
    assert params["code_challenge_method"] == "S256"
    assert params["code_challenge"] == code_challenge(started.code_verifier.get_secret_value())
    assert params["access_type"] == "online"  # no refresh token
    assert started.code_verifier.get_secret_value() not in started.authorization_url
    assert started.expires_in == 600


def test_start_rejects_redirect_uri_not_on_allowlist(service):
    for uri in ("https://evil.example/", "http://localhost:8501", REDIRECT_URI + "x"):
        with pytest.raises(OAuthRedirectError):
            service.start(UID, uri)


@pytest.mark.parametrize(
    "missing",
    ["google_oauth_client_id", "oauth_state_secret", "google_oauth_redirect_uris"],
)
def test_start_without_configuration_is_503(google, missing):
    service = google.service(oauth_settings(**{missing: [] if "uris" in missing else None}))
    with pytest.raises(OAuthNotConfiguredError) as exc:
        service.start(UID, REDIRECT_URI)
    assert exc.value.http_status == 503


def test_cloud_platform_scope_can_be_configured(google):
    service = google.service(oauth_settings(google_oauth_scope=CLOUD_PLATFORM_SCOPE))
    started, code = start_and_consent(google, service)
    assert query(started.authorization_url)["scope"] == CLOUD_PLATFORM_SCOPE
    assert exchange(service, started, code).scopes == (CLOUD_PLATFORM_SCOPE,)


def test_settings_reject_other_scopes():
    with pytest.raises(ValueError):
        oauth_settings(google_oauth_scope="https://www.googleapis.com/auth/drive")


def test_settings_reject_short_state_secret():
    with pytest.raises(ValueError):
        oauth_settings(oauth_state_secret="short")


# --- exchange ---


def test_exchange_returns_access_token_and_drops_refresh_token(google, service):
    started, code = start_and_consent(google, service)
    token = exchange(service, started, code)
    assert token.access_token.get_secret_value().startswith("ya29.")
    assert token.expires_in == 3599
    assert token.scopes == (VERTEX_AI_SCOPE,)
    assert not hasattr(token, "refresh_token")
    form = parse_qs(google.requests[-1].content.decode())
    assert form["client_secret"] == ["test-client-secret"]
    assert form["code_verifier"] == [started.code_verifier.get_secret_value()]


def test_state_from_another_user_is_rejected(google, service):
    started, code = start_and_consent(google, service, uid="someone-else")
    with pytest.raises(OAuthStateError) as exc:
        exchange(service, started, code)
    assert exc.value.reason == "uid_mismatch"
    assert google.requests == []  # never reached Google


def test_state_mismatch_from_another_sign_in_is_rejected(google, service):
    started, code = start_and_consent(google, service)
    other = service.start(UID, REDIRECT_URI)
    with pytest.raises(OAuthVerifierError):
        exchange(service, started, code, state=other.state)
    assert google.requests == []


def test_forged_state_is_rejected(google, service):
    started, code = start_and_consent(google, service)
    with pytest.raises(OAuthStateError):
        exchange(service, started, code, state=started.state[:-2] + "AA")


def test_verifier_that_does_not_match_state_is_rejected(google, service):
    started, code = start_and_consent(google, service)
    with pytest.raises(OAuthVerifierError):
        exchange(service, started, code, code_verifier=generate_code_verifier())
    assert google.requests == []


def test_redirect_uri_must_match_the_state(google):
    other = "https://sudohire.example/oauth"
    service = google.service(oauth_settings(google_oauth_redirect_uris=[REDIRECT_URI, other]))
    started, code = start_and_consent(google, service)
    with pytest.raises(OAuthStateError) as exc:
        exchange(service, started, code, redirect_uri=other)
    assert exc.value.reason == "redirect_mismatch"


def test_invalid_code_is_400(google, service):
    started, _ = start_and_consent(google, service)
    with pytest.raises(OAuthGrantError) as exc:
        exchange(service, started, "4/not-a-real-code")
    assert exc.value.http_status == 400
    assert exc.value.reason == "invalid_grant"


def test_code_cannot_be_used_twice(google, service):
    started, code = start_and_consent(google, service)
    exchange(service, started, code)
    with pytest.raises(OAuthGrantError):
        exchange(service, started, code)


def test_user_unticking_the_scope_is_403(google, service):
    started, code = start_and_consent(google, service, scope="openid email")
    with pytest.raises(OAuthScopeError) as exc:
        exchange(service, started, code)
    assert exc.value.http_status == 403


@pytest.mark.parametrize("error", ["invalid_client", "redirect_uri_mismatch"])
def test_client_misconfiguration_is_503(google, service, error):
    started, code = start_and_consent(google, service)
    google.token_reply = httpx.Response(400, json={"error": error})
    with pytest.raises(OAuthNotConfiguredError):
        exchange(service, started, code)


def test_wrong_client_secret_is_503(google):
    service = google.service(oauth_settings(google_oauth_client_secret="wrong"))
    started, code = start_and_consent(google, service)
    with pytest.raises(OAuthNotConfiguredError):
        exchange(service, started, code)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500, json={"error": "internal_failure"}),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={"token_type": "Bearer"}),
        httpx.Response(200, json={"access_token": "", "expires_in": 3599}),
    ],
)
def test_google_failures_and_bad_replies_are_503(google, service, reply):
    started, code = start_and_consent(google, service)
    google.token_reply = reply
    with pytest.raises(OAuthUnavailableError):
        exchange(service, started, code)


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout("slow"), httpx.ConnectError("down")])
def test_network_failure_is_503(google, service, failure):
    started, code = start_and_consent(google, service)
    google.fail_with = failure
    with pytest.raises(OAuthUnavailableError):
        exchange(service, started, code)


def test_redirect_errors_never_echo_google_text():
    with pytest.raises(OAuthAccessDeniedError) as denied:
        FakeGoogle().service().raise_for_redirect_error("access_denied")
    assert denied.value.http_status == 403
    with pytest.raises(OAuthAuthorizationError) as other:
        FakeGoogle().service().raise_for_redirect_error("weird_new_error")
    assert other.value.reason == "other"


def test_nothing_secret_is_logged(google, service, caplog):
    caplog.set_level(logging.DEBUG)
    started, code = start_and_consent(google, service)
    token = exchange(service, started, code)
    with pytest.raises(OAuthGrantError):
        exchange(service, started, code)
    service.verify_access_token(token.access_token)
    with pytest.raises(InvalidAccessTokenError):
        service.verify_access_token(SecretStr("ya29.bogus"))
    secrets_seen = [
        code,
        started.state,
        started.code_verifier.get_secret_value(),
        token.access_token.get_secret_value(),
        "ya29.bogus",
        "test-client-secret",
        STATE_SECRET,
    ]
    for value in secrets_seen:
        assert value not in caplog.text


# --- verify_access_token ---


def test_valid_token_passes(google, service):
    google.add_token("ya29.good")
    info = service.verify_access_token(SecretStr("ya29.good"))
    assert info.scopes == (VERTEX_AI_SCOPE,)
    assert info.expires_in > 0
    # Sent in the body, never in the URL.
    request = google.requests[-1]
    assert "ya29.good" not in str(request.url)
    assert request.method == "POST"


def test_invalid_or_expired_token_is_401(google, service):
    with pytest.raises(InvalidAccessTokenError) as exc:
        service.verify_access_token(SecretStr("ya29.expired-or-unknown"))
    assert exc.value.http_status == 401


def test_token_for_another_client_is_401(google, service):
    google.add_token("ya29.other-app", aud="999-other.apps.googleusercontent.com")
    with pytest.raises(InvalidAccessTokenError):
        service.verify_access_token(SecretStr("ya29.other-app"))


def test_token_without_vertex_scope_is_401(google, service):
    google.add_token("ya29.drive-only", scope="https://www.googleapis.com/auth/drive.file")
    with pytest.raises(InvalidAccessTokenError) as exc:
        service.verify_access_token(SecretStr("ya29.drive-only"))
    assert exc.value.reason == "insufficient_scope"


def test_token_at_expiry_is_401(google, service):
    google.add_token("ya29.done", expires_in=0)
    with pytest.raises(InvalidAccessTokenError):
        service.verify_access_token(SecretStr("ya29.done"))


def test_tokeninfo_outage_is_503(google, service):
    google.tokeninfo_reply = httpx.Response(503)
    with pytest.raises(OAuthUnavailableError):
        service.verify_access_token(SecretStr("ya29.any"))
