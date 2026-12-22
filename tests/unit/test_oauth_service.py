"""GoogleOAuthService.verify_access_token against FakeGoogle's tokeninfo.

The access token comes from the user's Google sign-in in the Streamlit app;
the API only checks it: valid, issued to our client, Vertex AI scope.
"""

import logging

import httpx
import pytest
from fake_google_oauth import FakeGoogle, oauth_settings
from pydantic import SecretStr

from core.config import CLOUD_PLATFORM_SCOPE, VERTEX_AI_SCOPE
from services.oauth_service import (
    InvalidAccessTokenError,
    OAuthNotConfiguredError,
    OAuthUnavailableError,
)


@pytest.fixture
def google():
    return FakeGoogle()


@pytest.fixture
def service(google):
    return google.service()


def test_without_client_id_is_503(google):
    service = google.service(oauth_settings(google_oauth_client_id=""))
    with pytest.raises(OAuthNotConfiguredError) as exc:
        service.verify_access_token(SecretStr("ya29.any"))
    assert exc.value.http_status == 503
    assert not google.requests


def test_cloud_platform_scope_is_accepted(google, service):
    google.add_token("ya29.broad", scope=f"openid {CLOUD_PLATFORM_SCOPE}")
    assert service.verify_access_token(SecretStr("ya29.broad")).scopes[-1] == CLOUD_PLATFORM_SCOPE


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout("slow"), httpx.ConnectError("down")])
def test_network_failure_is_503(google, service, failure):
    google.fail_with = failure
    with pytest.raises(OAuthUnavailableError):
        service.verify_access_token(SecretStr("ya29.any"))


def test_nothing_secret_is_logged(google, service, caplog):
    caplog.set_level(logging.DEBUG)
    google.add_token("ya29.good-secret")
    service.verify_access_token(SecretStr("ya29.good-secret"))
    with pytest.raises(InvalidAccessTokenError):
        service.verify_access_token(SecretStr("ya29.bogus"))
    assert "ya29.good-secret" not in caplog.text
    assert "ya29.bogus" not in caplog.text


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
