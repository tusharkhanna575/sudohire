"""Firebase ID-token verification: who is calling the API.

Two Google credentials exist in sudohire and they must never be mixed up:

1. Firebase ID token (this module). The Streamlit app signs the user in with
   Firebase Google Sign-In and sends the resulting ID token as
   ``Authorization: Bearer <token>``. It proves *who the user is* to our API.
   It is a JWT signed by Google for our Firebase project and lasts one hour.
2. Google OAuth access token (services.oauth_service, providers.credentials). The user grants
   it in the same Google sign-in (extra Vertex AI scope) so Vertex AI runs in
   *their* Google Cloud project.

A Firebase ID token grants no access to Vertex AI or any other Google API, and
the OAuth access token proves nothing to this API about who the user is.

How verification works: ``firebase_admin.auth.verify_id_token`` checks the
JWT's signature against Google's public certificates (fetched once, then cached
in memory per Cache-Control, so a warm Lambda does not refetch), its audience
and issuer against our Firebase project id, and its expiry. That needs only
the project id, not a service account key.

``check_revoked=True`` adds a call to the Firebase Auth API on every request
to catch revoked sessions and disabled users. That call needs Google
credentials (Application Default Credentials: on Lambda, a workload identity
federation config pointed to by GOOGLE_APPLICATION_CREDENTIALS; never a
committed key file) and adds latency, so it is off unless
FIREBASE_CHECK_REVOKED=true.

Tokens are never logged, never put in exception messages and never stored.
"""

from __future__ import annotations

import logging
import threading

import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import credentials as firebase_credentials
from firebase_admin import exceptions as firebase_exceptions
from google.auth import exceptions as google_auth_exceptions
from google.auth.credentials import AnonymousCredentials
from pydantic import BaseModel, ConfigDict

from core.config import Settings, get_settings

logger = logging.getLogger(__name__)

# A named app, so this module never collides with a default app created elsewhere.
FIREBASE_APP_NAME = "sudohire-auth"

_app: firebase_admin.App | None = None
_app_lock = threading.Lock()


class AuthenticatedUser(BaseModel):
    """The minimal identity taken from a verified Firebase ID token."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uid: str
    email: str | None = None
    email_verified: bool = False


class AuthenticationError(Exception):
    """The caller is not authenticated. Maps to HTTP 401.

    ``reason`` is a fixed, safe code (missing, invalid, expired, revoked,
    disabled) suitable for logs and the WWW-Authenticate header. The message
    never contains the token.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class AuthUnavailableError(Exception):
    """Authentication cannot be checked right now (config or Google outage). HTTP 503."""


def get_firebase_app(settings: Settings | None = None) -> firebase_admin.App:
    """Initialise the Firebase Admin SDK on first use and reuse it afterwards.

    Lazy, so importing the app (tests, cold-start code paths that never
    authenticate) needs no Firebase configuration.

    Credentials: plain ID-token verification only reads Google's public
    certificates, so it runs with anonymous credentials and needs no Google
    identity at all (the usual case on AWS Lambda). The SDK still builds its
    auth client from the app credential, which is why the credential is chosen
    here rather than left to Application Default Credentials. Only revocation
    checks call an authenticated Google API, so only then is ADC used.
    """
    global _app
    if _app is not None:
        return _app
    with _app_lock:
        if _app is None:
            settings = settings or get_settings()
            if not settings.firebase_project_id:
                raise AuthUnavailableError("Authentication is not configured")
            credential = (
                firebase_credentials.ApplicationDefault()
                if settings.firebase_check_revoked
                else AnonymousCredentials()
            )
            _app = firebase_admin.initialize_app(
                credential=credential,
                options={"projectId": settings.firebase_project_id},
                name=FIREBASE_APP_NAME,
            )
    return _app


def reset_firebase_app() -> None:
    """Forget the cached app. For tests and configuration reloads only."""
    global _app
    with _app_lock:
        if _app is not None:
            firebase_admin.delete_app(_app)
        _app = None


def verify_firebase_token(id_token: str, settings: Settings | None = None) -> AuthenticatedUser:
    """Verify a Firebase ID token and return the user it identifies.

    Blocking: the first call fetches Google's certificates and a revocation
    check calls the Firebase Auth API, so call it from a worker thread.

    Raises AuthenticationError (401) for a bad token and AuthUnavailableError
    (503) when verification itself cannot run.
    """
    settings = settings or get_settings()
    if not id_token:
        raise AuthenticationError("missing", "Authentication required")
    app = get_firebase_app(settings)
    try:
        claims = firebase_auth.verify_id_token(
            id_token,
            app=app,
            check_revoked=settings.firebase_check_revoked,
            clock_skew_seconds=settings.firebase_clock_skew_seconds,
        )
    # Order matters: Expired and Revoked are subclasses of InvalidIdTokenError.
    except firebase_auth.ExpiredIdTokenError:
        raise AuthenticationError("expired", "Token has expired") from None
    except firebase_auth.RevokedIdTokenError:
        raise AuthenticationError("revoked", "Token has been revoked") from None
    except firebase_auth.UserDisabledError:
        raise AuthenticationError("disabled", "User account is disabled") from None
    except (firebase_auth.InvalidIdTokenError, ValueError):
        # ValueError: malformed input the SDK rejects before verification.
        raise AuthenticationError("invalid", "Invalid authentication token") from None
    except firebase_auth.CertificateFetchError:
        logger.warning("Firebase certificate fetch failed")
        raise AuthUnavailableError("Authentication service unavailable") from None
    except google_auth_exceptions.DefaultCredentialsError:
        # FIREBASE_CHECK_REVOKED=true but no Google credentials are configured.
        logger.warning("Firebase revocation check has no Google credentials")
        raise AuthUnavailableError("Authentication is not configured") from None
    except firebase_exceptions.FirebaseError as exc:
        # Revocation lookups can fail on credentials or network; not the caller's fault.
        logger.warning("Firebase token check failed | code=%s", exc.code)
        raise AuthUnavailableError("Authentication service unavailable") from None

    uid = claims.get("uid") or claims.get("sub")
    if not uid:
        raise AuthenticationError("invalid", "Invalid authentication token")
    return AuthenticatedUser(
        uid=uid,
        email=claims.get("email"),
        email_verified=bool(claims.get("email_verified", False)),
    )
