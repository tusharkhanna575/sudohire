"""Unit tests for core.security: Firebase ID-token verification.

firebase_admin.initialize_app and auth.verify_id_token are replaced, so no
credentials, certificates or network are touched.
"""

import logging

import pytest
from firebase_admin import auth as firebase_auth
from firebase_admin import exceptions as firebase_exceptions
from google.auth import exceptions as google_auth_exceptions
from pydantic import ValidationError

from core import security
from core.config import Settings
from core.security import (
    AuthenticatedUser,
    AuthenticationError,
    AuthUnavailableError,
    verify_firebase_token,
)

TOKEN = "eyJhbGciOiJSUzI1NiJ9.fake-firebase-id-token.signature"
SETTINGS = Settings(firebase_project_id="sudohire-test", _env_file=None)


@pytest.fixture(autouse=True)
def fake_firebase(monkeypatch):
    """Stub the SDK; record initialize_app and verify_id_token calls."""
    calls = {"init": [], "verify": []}
    sentinel_app = object()

    def fake_initialize_app(credential=None, options=None, name=None):
        calls["init"].append({"credential": credential, "options": options, "name": name})
        return sentinel_app

    monkeypatch.setattr(security, "_app", None)
    monkeypatch.setattr(security.firebase_admin, "initialize_app", fake_initialize_app)
    calls["app"] = sentinel_app
    return calls


def use_verify(monkeypatch, calls, result=None, error=None):
    def fake_verify(id_token, app=None, check_revoked=False, clock_skew_seconds=0):
        calls["verify"].append(
            {
                "token": id_token,
                "app": app,
                "check_revoked": check_revoked,
                "skew": clock_skew_seconds,
            }
        )
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(security.firebase_auth, "verify_id_token", fake_verify)


def test_valid_token_returns_minimal_user(monkeypatch, fake_firebase):
    use_verify(
        monkeypatch,
        fake_firebase,
        result={"uid": "abc123", "sub": "abc123", "email": "a@b.com", "email_verified": True},
    )
    user = verify_firebase_token(TOKEN, SETTINGS)
    assert user == AuthenticatedUser(uid="abc123", email="a@b.com", email_verified=True)
    call = fake_firebase["verify"][0]
    assert call["token"] == TOKEN
    assert call["app"] is fake_firebase["app"]
    assert call["check_revoked"] is False
    assert call["skew"] == SETTINGS.firebase_clock_skew_seconds


def test_user_without_email(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"sub": "phone-user"})
    user = verify_firebase_token(TOKEN, SETTINGS)
    assert user.uid == "phone-user"
    assert user.email is None
    assert user.email_verified is False


def test_claims_without_uid_are_rejected(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"email": "a@b.com"})
    with pytest.raises(AuthenticationError) as info:
        verify_firebase_token(TOKEN, SETTINGS)
    assert info.value.reason == "invalid"


def test_check_revoked_follows_settings(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"uid": "u"})
    settings = Settings(
        firebase_project_id="sudohire-test", firebase_check_revoked=True, _env_file=None
    )
    verify_firebase_token(TOKEN, settings)
    assert fake_firebase["verify"][0]["check_revoked"] is True


def test_app_is_initialised_lazily_once_with_project_id(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"uid": "u"})
    assert fake_firebase["init"] == []
    verify_firebase_token(TOKEN, SETTINGS)
    verify_firebase_token(TOKEN, SETTINGS)
    assert len(fake_firebase["init"]) == 1
    init = fake_firebase["init"][0]
    assert init["options"] == {"projectId": "sudohire-test"}
    assert init["name"] == security.FIREBASE_APP_NAME
    # Verification without revocation checks needs no Google identity.
    assert isinstance(init["credential"], security.AnonymousCredentials)


def test_revocation_checks_use_application_default_credentials(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"uid": "u"})
    settings = Settings(
        firebase_project_id="sudohire-test", firebase_check_revoked=True, _env_file=None
    )
    verify_firebase_token(TOKEN, settings)
    # ApplicationDefault resolves lazily: no key file is read at init.
    assert isinstance(
        fake_firebase["init"][0]["credential"], security.firebase_credentials.ApplicationDefault
    )


def test_missing_project_id_is_unavailable(monkeypatch, fake_firebase):
    use_verify(monkeypatch, fake_firebase, result={"uid": "u"})
    with pytest.raises(AuthUnavailableError):
        verify_firebase_token(TOKEN, Settings(firebase_project_id=None, _env_file=None))
    assert fake_firebase["init"] == []
    assert fake_firebase["verify"] == []


def test_empty_token_is_missing(fake_firebase):
    with pytest.raises(AuthenticationError) as info:
        verify_firebase_token("", SETTINGS)
    assert info.value.reason == "missing"
    assert fake_firebase["init"] == []


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (firebase_auth.ExpiredIdTokenError("expired", cause=None), "expired"),
        (firebase_auth.RevokedIdTokenError("revoked"), "revoked"),
        (firebase_auth.UserDisabledError("disabled"), "disabled"),
        (firebase_auth.InvalidIdTokenError("bad signature"), "invalid"),
        (ValueError("not a string"), "invalid"),
    ],
)
def test_token_errors_map_to_authentication_error(monkeypatch, fake_firebase, error, reason):
    use_verify(monkeypatch, fake_firebase, error=error)
    with pytest.raises(AuthenticationError) as info:
        verify_firebase_token(TOKEN, SETTINGS)
    assert info.value.reason == reason
    assert TOKEN not in str(info.value)
    # The SDK error (which may quote token details) is not chained.
    assert info.value.__cause__ is None


@pytest.mark.parametrize(
    "error",
    [
        firebase_auth.CertificateFetchError("network down", cause=None),
        firebase_exceptions.UnavailableError("backend down"),
        firebase_exceptions.PermissionDeniedError("no ADC permission"),
        google_auth_exceptions.DefaultCredentialsError("no ADC"),
    ],
)
def test_verification_failures_are_unavailable(monkeypatch, fake_firebase, error, caplog):
    use_verify(monkeypatch, fake_firebase, error=error)
    with caplog.at_level(logging.DEBUG), pytest.raises(AuthUnavailableError):
        verify_firebase_token(TOKEN, SETTINGS)
    assert TOKEN not in caplog.text


def test_user_model_is_frozen_and_strict():
    user = AuthenticatedUser(uid="u")
    with pytest.raises(ValidationError):
        user.uid = "other"
    with pytest.raises(ValidationError):
        AuthenticatedUser(uid="u", access_token="x")
