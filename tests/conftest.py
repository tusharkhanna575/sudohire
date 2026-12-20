"""Shared test setup for every layer.

Layout (see README "Testing"):
- tests/unit/         one module at a time, collaborators faked
- tests/integration/  FastAPI app, auth, OAuth and the analysis workflow end to end
- tests/contract/     interfaces other code relies on: AIProvider, API schemas
- tests/support/      shared helpers: fake Google OAuth, scripted LLM replies,
                      PDF builders, network guard (importable by module name)
Frontend tests live under unit/frontend and integration/frontend.

Each test gets a layer marker from its folder (unit, integration, contract,
plus frontend), so `pytest -m unit` runs one layer.

No test may reach the network: support/network_guard.py makes any
non-loopback connection or DNS lookup fail.

Every route except /health requires a Firebase ID token. Tests that are not
about authentication run as a fixed signed-in user through a dependency
override, so they need no token and make no network calls. Tests marked
``real_auth`` run the real get_current_user (with verify_id_token mocked).

Google's OAuth endpoints are never called: every test gets a FakeGoogle
(tests/support/fake_google_oauth.py) behind the real GoogleOAuthService.
Register a Vertex access token with ``fake_google.add_token(...)``.
"""

from pathlib import Path

# Must come first: stops Settings and the Streamlit app reading local .env files.
import settings_isolation  # noqa: F401  # isort: skip

import network_guard
import pytest
from analysis_fakes import fake_factory, fast_settings, scripted_provider
from fake_google_oauth import FakeGoogle
from fastapi.testclient import TestClient

from api.dependencies import get_current_user
from core.security import AuthenticatedUser
from main import app
from services.analysis_service import AnalysisService
from services.oauth_service import get_oauth_service
from services.vertex_setup_service import get_vertex_setup_service

TEST_USER = AuthenticatedUser(uid="test-user-uid", email="jane@example.com", email_verified=True)

TESTS_DIR = Path(__file__).resolve().parent
LAYERS = ("unit", "integration", "contract")


def pytest_configure(config):
    network_guard.install()


def pytest_unconfigure(config):
    network_guard.uninstall()


def pytest_collection_modifyitems(config, items):
    for item in items:
        try:
            parts = Path(item.fspath).resolve().relative_to(TESTS_DIR).parts
        except ValueError:
            continue
        if parts and parts[0] in LAYERS:
            item.add_marker(getattr(pytest.mark, parts[0]))
        if "frontend" in parts:
            item.add_marker(pytest.mark.frontend)


@pytest.fixture(autouse=True)
def _signed_in_user(request):
    if request.node.get_closest_marker("real_auth"):
        app.dependency_overrides.pop(get_current_user, None)
        yield
        return
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    yield
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture(autouse=True)
def fake_google():
    google = FakeGoogle()
    service = google.service()
    setup = google.setup_service()
    app.dependency_overrides[get_oauth_service] = lambda: service
    app.dependency_overrides[get_vertex_setup_service] = lambda: setup
    yield google
    app.dependency_overrides.pop(get_oauth_service, None)
    app.dependency_overrides.pop(get_vertex_setup_service, None)


@pytest.fixture
def api_client():
    """A TestClient for the real app; clears every override it leaves behind."""
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def make_service():
    """Build an AnalysisService over a scripted FakeProvider (see support/analysis_fakes.py)."""

    def _make(overrides: dict | None = None, settings=None):
        provider = scripted_provider(overrides)
        service = AnalysisService(fake_factory(provider), settings=settings or fast_settings())
        return service, provider

    return _make
