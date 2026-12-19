"""Shared test setup.

Every route except /health requires a Firebase ID token. Tests that are not
about authentication run as a fixed signed-in user through a dependency
override, so they need no token and make no network calls. Tests marked
``real_auth`` run the real get_current_user (with verify_id_token mocked).
"""

import pytest

from api.dependencies import get_current_user
from core.security import AuthenticatedUser
from main import app

TEST_USER = AuthenticatedUser(uid="test-user-uid", email="jane@example.com", email_verified=True)


@pytest.fixture(autouse=True)
def _signed_in_user(request):
    if request.node.get_closest_marker("real_auth"):
        app.dependency_overrides.pop(get_current_user, None)
        yield
        return
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    yield
    app.dependency_overrides.pop(get_current_user, None)
