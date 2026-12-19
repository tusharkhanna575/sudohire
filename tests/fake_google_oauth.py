"""An in-memory stand-in for Google's OAuth endpoints, on httpx.MockTransport.

GoogleOAuthService runs unchanged against it, so tests exercise the real
request building and response handling with no network. It behaves like
Google where the tests depend on it:

- authorize() plays the consent screen: it reads the authorization URL and
  issues a one-time code bound to the code_challenge and redirect URI.
- /token checks client id and secret, the code (single use), the redirect URI
  and the PKCE verifier against the stored challenge.
- /tokeninfo answers for tokens it issued (or registered with add_token) and
  returns invalid_token for anything else.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlsplit

import httpx

from core.config import VERTEX_AI_SCOPE, Settings
from services.oauth_service import TOKEN_ENDPOINT, TOKENINFO_ENDPOINT, GoogleOAuthService

CLIENT_ID = "1234567890-test.apps.googleusercontent.com"
CLIENT_SECRET = "test-client-secret"
STATE_SECRET = "s" * 48
REDIRECT_URI = "http://localhost:8501/"


def oauth_settings(**overrides) -> Settings:
    values = {
        "google_oauth_client_id": CLIENT_ID,
        "google_oauth_client_secret": CLIENT_SECRET,
        "google_oauth_redirect_uris": [REDIRECT_URI],
        "oauth_state_secret": STATE_SECRET,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


@dataclass
class _Grant:
    challenge: str
    redirect_uri: str
    scope: str


@dataclass
class FakeGoogle:
    client_id: str = CLIENT_ID
    client_secret: str = CLIENT_SECRET
    tokens: dict[str, dict] = field(default_factory=dict)
    codes: dict[str, _Grant] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    # Set to make the next /token or /tokeninfo reply with this response.
    token_reply: httpx.Response | None = None
    tokeninfo_reply: httpx.Response | None = None
    # Set to raise this exception for every request (network failure).
    fail_with: Exception | None = None

    def authorize(self, authorization_url: str, *, scope: str | None = None) -> str:
        """Simulate the user consenting; return the code Google would redirect with."""
        params = {k: v[0] for k, v in parse_qs(urlsplit(authorization_url).query).items()}
        assert params["client_id"] == self.client_id
        assert params["code_challenge_method"] == "S256"
        code = "4/" + secrets.token_urlsafe(24)
        self.codes[code] = _Grant(
            challenge=params["code_challenge"],
            redirect_uri=params["redirect_uri"],
            scope=params["scope"] if scope is None else scope,
        )
        return code

    def add_token(
        self,
        token: str,
        *,
        aud: str | None = None,
        scope: str = VERTEX_AI_SCOPE,
        expires_in: int = 3599,
    ) -> str:
        self.tokens[token] = {
            "aud": aud or self.client_id,
            "azp": aud or self.client_id,
            "scope": scope,
            "expires_in": str(expires_in),
        }
        return token

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def service(self, settings: Settings | None = None) -> GoogleOAuthService:
        client = httpx.Client(transport=self.transport())
        return GoogleOAuthService(settings or oauth_settings(), http_client=client)

    # --- endpoints ---

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        url = str(request.url)
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        if url == TOKEN_ENDPOINT:
            return self.token_reply or self._token(form)
        if url == TOKENINFO_ENDPOINT:
            return self.tokeninfo_reply or self._tokeninfo(form)
        return httpx.Response(404)

    def _token(self, form: dict) -> httpx.Response:
        if form.get("client_id") != self.client_id or form.get("client_secret") != (
            self.client_secret
        ):
            return httpx.Response(401, json={"error": "invalid_client"})
        if form.get("grant_type") != "authorization_code":
            return httpx.Response(400, json={"error": "unsupported_grant_type"})
        grant = self.codes.pop(form.get("code", ""), None)  # single use
        if grant is None:
            return httpx.Response(
                400, json={"error": "invalid_grant", "error_description": "Bad Request"}
            )
        if form.get("redirect_uri") != grant.redirect_uri:
            return httpx.Response(400, json={"error": "redirect_uri_mismatch"})
        if _challenge(form.get("code_verifier", "")) != grant.challenge:
            return httpx.Response(
                400, json={"error": "invalid_grant", "error_description": "Missing code verifier."}
            )
        token = self.add_token("ya29." + secrets.token_urlsafe(32), scope=grant.scope)
        return httpx.Response(
            200,
            json={
                "access_token": token,
                "expires_in": 3599,
                "scope": grant.scope,
                "token_type": "Bearer",
                # Google would not send this for access_type=online; the
                # service must drop it if it ever does.
                "refresh_token": "1//should-be-dropped",
            },
        )

    def _tokeninfo(self, form: dict) -> httpx.Response:
        info = self.tokens.get(form.get("access_token", ""))
        if info is None:
            return httpx.Response(
                400, json={"error": "invalid_token", "error_description": "Invalid Value"}
            )
        return httpx.Response(200, json=info)
