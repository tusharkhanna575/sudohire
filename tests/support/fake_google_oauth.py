"""An in-memory stand-in for the Google endpoints the API calls, on httpx.MockTransport.

GoogleOAuthService and VertexSetupService run unchanged against it, so tests
exercise the real request building and response handling with no network.
It behaves like Google where the tests depend on it:

- /tokeninfo answers for tokens it issued (or registered with add_token) and
  returns invalid_token for anything else.
- Resource Manager projects:search returns ``projects`` (add_project) for a
  known token, and Vertex AI generateContent answers per project: 200 for a
  ready project, or Google's 403 with an ErrorInfo reason (SERVICE_DISABLED,
  BILLING_DISABLED, IAM_PERMISSION_DENIED).
- Vertex AI enforces OAuth scopes per method, as in Google's discovery
  document: countTokens needs cloud-platform, generateContent also takes
  aiplatform. A token without one gets 403 ACCESS_TOKEN_SCOPE_INSUFFICIENT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import parse_qs

import httpx

from core.config import CLOUD_PLATFORM_SCOPE, VERTEX_AI_SCOPE, Settings
from services.oauth_service import TOKENINFO_ENDPOINT, GoogleOAuthService
from services.vertex_setup_service import (
    PROJECTS_SEARCH_ENDPOINT,
    VERTEX_ENDPOINT,
    VertexSetupService,
)

#: OAuth scopes Google accepts per Vertex AI method (discovery revision 20261218).
VERTEX_METHOD_SCOPES = {
    "generateContent": {VERTEX_AI_SCOPE, CLOUD_PLATFORM_SCOPE},
    "countTokens": {CLOUD_PLATFORM_SCOPE},
}
CLIENT_ID = "1234567890-test.apps.googleusercontent.com"


def oauth_settings(**overrides) -> Settings:
    values = {"google_oauth_client_id": CLIENT_ID}
    values.update(overrides)
    return Settings(_env_file=None, **values)


@dataclass
class FakeGoogle:
    client_id: str = CLIENT_ID
    tokens: dict[str, dict] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    # Set to make /tokeninfo reply with this response.
    tokeninfo_reply: httpx.Response | None = None
    # Set to raise this exception for every request (network failure).
    fail_with: Exception | None = None
    # Resource Manager projects, and the Vertex AI answer for each project id:
    # "ready" or an ErrorInfo reason. Unlisted projects answer IAM_PERMISSION_DENIED.
    projects: list[dict] = field(default_factory=list)
    vertex: dict[str, str] = field(default_factory=dict)
    search_reply: httpx.Response | None = None

    def add_project(self, project_id: str, created: str, vertex: str = "ready", name=None):
        self.projects.append(
            {
                "projectId": project_id,
                "displayName": name or project_id.replace("-", " ").title(),
                "createTime": created,
                "state": "ACTIVE",
            }
        )
        self.vertex[project_id] = vertex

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

    def setup_service(self, settings: Settings | None = None) -> VertexSetupService:
        settings = settings or oauth_settings()
        client = httpx.Client(transport=self.transport())
        return VertexSetupService(settings, self.service(settings), http_client=client)

    # --- endpoints ---

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        url = str(request.url)
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        if url == TOKENINFO_ENDPOINT:
            return self.tokeninfo_reply or self._tokeninfo(form)
        if url.startswith(PROJECTS_SEARCH_ENDPOINT):
            return self.search_reply or self._search(request)
        if url.startswith(VERTEX_ENDPOINT) and url.rpartition(":")[2] in VERTEX_METHOD_SCOPES:
            return self._vertex(request, url.rpartition(":")[2])
        return httpx.Response(404)

    def _bearer_known(self, request: httpx.Request) -> bool:
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        return token in self.tokens

    def _search(self, request: httpx.Request) -> httpx.Response:
        if not self._bearer_known(request):
            return httpx.Response(401, json={"error": {"code": 401, "status": "UNAUTHENTICATED"}})
        assert request.url.params["query"] == "state:ACTIVE"
        return httpx.Response(200, json={"projects": self.projects} if self.projects else {})

    def _vertex(self, request: httpx.Request, method: str) -> httpx.Response:
        if not self._bearer_known(request):
            return httpx.Response(401, json={"error": {"code": 401, "status": "UNAUTHENTICATED"}})
        token = request.headers["Authorization"].removeprefix("Bearer ")
        if not VERTEX_METHOD_SCOPES[method] & set(self.tokens[token]["scope"].split()):
            return google_error(403, "ACCESS_TOKEN_SCOPE_INSUFFICIENT")
        project = request.url.path.split("/projects/")[1].split("/")[0]
        answer = self.vertex.get(project, "IAM_PERMISSION_DENIED")
        if answer == "ready":
            return httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS"}]})
        return google_error(403, answer)

    def _tokeninfo(self, form: dict) -> httpx.Response:
        info = self.tokens.get(form.get("access_token", ""))
        if info is None:
            return httpx.Response(
                400, json={"error": "invalid_token", "error_description": "Invalid Value"}
            )
        return httpx.Response(200, json=info)


def google_error(status: int, reason: str) -> httpx.Response:
    """A Google API error body with a google.rpc.ErrorInfo detail."""
    detail = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}
    return httpx.Response(
        status,
        json={
            "error": {
                "code": status,
                "message": "secret details that must not leak",
                "status": "PERMISSION_DENIED",
                "details": [detail],
            }
        },
    )
