"""sudohire Streamlit frontend.

Run from the frontend folder (so Streamlit finds .streamlit/ and .env):

    cd frontend && streamlit run app.py

Flow:
1. "Sign in with Google" (st.login, OpenID Connect). Google's ID token is
   exchanged for a Firebase ID token (sudohire_ui.firebase_auth), which every
   API call sends as ``Authorization: Bearer``.
2. For Vertex AI only: "Connect Google Cloud" runs the API's PKCE flow
   (/auth/google/start and /callback). Google's consent page opens in a new
   tab; sudohire_ui.oauth_handoff carries the code back to this session.
3. Upload a resume PDF, paste a job description, pick a provider, analyze.
4. The dashboard shows the job-fit estimate and everything behind it.

All tokens, the PKCE verifier and the result live in st.session_state
(server memory, per browser session). Nothing is logged or written to disk.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from sudohire_ui import presenters as p
from sudohire_ui.api_client import PROVIDERS, ApiError, SudohireApiClient, VertexAccess
from sudohire_ui.config import ConfigError, FrontendConfig
from sudohire_ui.firebase_auth import FirebaseAuthClient, FirebaseAuthError, FirebaseSession
from sudohire_ui.health import BADGE_CSS, badge_html, check_health
from sudohire_ui.oauth_handoff import OAuthHandoff
from sudohire_ui.session import (
    K_FIREBASE,
    K_GOOGLE,
    K_NOTICE,
    K_PENDING,
    K_RESULT,
    GoogleAccess,
    PendingGoogleSignIn,
    clear_session,
    drop_pending_sign_in,
    valid_google_access,
)
from sudohire_ui.validation import (
    validate_job_description,
    validate_resume,
    validate_vertex_target,
)
from sudohire_ui.views import render_dashboard

load_dotenv(Path(__file__).with_name(".env"))

# httpx logs every request line at INFO. URLs carry no tokens, but keep the
# frontend's log free of request detail altogether.
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

st.set_page_config(page_title="sudohire", layout="wide")

_OAUTH_ERROR = re.compile(r"^[a-z_]{1,64}$")
_MAX_PARAM = 2048


# --- shared, process-wide objects (no user data) ---------------------------------


@st.cache_resource
def get_config() -> FrontendConfig:
    return FrontendConfig.from_env()


@st.cache_resource
def get_handoff() -> OAuthHandoff:
    return OAuthHandoff()


@st.cache_resource
def get_api() -> SudohireApiClient:
    cfg = get_config()
    return SudohireApiClient(cfg.api_base_url, timeout_seconds=cfg.api_timeout_seconds)


@st.cache_resource
def get_health_api() -> SudohireApiClient:
    # Its own client with a short timeout, so a hung API shows red within seconds.
    return SudohireApiClient(get_config().api_base_url, timeout_seconds=5.0)


@st.cache_resource
def get_firebase() -> FirebaseAuthClient:
    return FirebaseAuthClient(get_config().firebase_api_key)


# --- helpers ------------------------------------------------------------------------


def sign_out() -> None:
    clear_session(st.session_state, get_handoff())
    st.logout()  # Deletes Streamlit's login cookie and starts a fresh session.
    st.stop()


def sign_in_again(message: str) -> None:
    st.warning(message)
    if st.button("Sign in again", type="primary"):
        sign_out()
    st.stop()


def auth_configured() -> bool:
    try:
        return "auth" in st.secrets
    except FileNotFoundError:
        return False


def firebase_token() -> str:
    """A Firebase ID token valid for at least two more minutes."""
    session: FirebaseSession = st.session_state[K_FIREBASE]
    try:
        session = get_firebase().ensure_fresh(session)
    except FirebaseAuthError as exc:
        st.session_state.pop(K_FIREBASE, None)
        if exc.needs_reauth:
            sign_in_again("Your sudohire session has expired.")
        st.error("Could not refresh your sudohire session. Try again shortly.")
        st.stop()
    st.session_state[K_FIREBASE] = session
    return session.id_token


def handle_api_error(exc: ApiError) -> None:
    message, action = p.describe_error(exc)
    if action == p.ACTION_FIREBASE_SIGN_IN:
        st.session_state.pop(K_FIREBASE, None)
    elif action == p.ACTION_GOOGLE_SIGN_IN:
        st.session_state.pop(K_GOOGLE, None)
    st.error(p.md_escape(message))


def render_health_badge(cfg: FrontendConfig) -> None:
    """The API status pill at the top right, refreshed every HEALTH_POLL_SECONDS."""
    st.markdown(BADGE_CSS, unsafe_allow_html=True)
    interval = cfg.health_poll_seconds or None

    @st.fragment(run_every=interval)
    def badge() -> None:
        st.markdown(badge_html(check_health(get_health_api())), unsafe_allow_html=True)

    badge()


# --- pages ------------------------------------------------------------------------


def render_oauth_return() -> None:
    """The tab Google redirected to: hand the code to the waiting session."""
    params = st.query_params
    state = params.get("state", "")
    code = params.get("code") or None
    error = params.get("error") or None
    st.query_params.clear()  # Take the code out of the address bar.

    delivered = False
    if 0 < len(state) <= _MAX_PARAM:
        if code and len(code) <= _MAX_PARAM:
            delivered = get_handoff().deliver(state, code=code)
        elif error:
            safe_error = error if _OAUTH_ERROR.match(error) else "invalid_request"
            delivered = get_handoff().deliver(state, error=safe_error)

    st.title("sudohire")
    if delivered:
        st.success(
            "Google's answer was received. Go back to the sudohire tab to continue; "
            "you can close this tab."
        )
    else:
        st.error(
            "This Google sign-in link is unknown, already used or expired. "
            "Start again from the sudohire tab."
        )


def render_landing() -> None:
    st.title("sudohire")
    st.write(
        "Compare your resume with a job description: an explainable job-fit estimate, "
        "matched and missing skills, and truthful suggestions to improve your resume."
    )
    st.info(
        "When you run an analysis, your resume and the job description are sent to the AI "
        "provider you choose (Google Vertex AI or AWS Bedrock). sudohire does not store them."
    )
    if not auth_configured():
        st.error(
            "Sign-in is not configured: copy .streamlit/secrets.toml.example to "
            ".streamlit/secrets.toml and fill in the [auth] section."
        )
        return
    if st.button("Sign in with Google", type="primary"):
        st.login()


def ensure_firebase_session() -> FirebaseSession:
    session = st.session_state.get(K_FIREBASE)
    if isinstance(session, FirebaseSession):
        firebase_token()  # Refreshes if close to expiry.
        return st.session_state[K_FIREBASE]

    exp = st.user.get("exp")
    if isinstance(exp, (int, float)) and exp <= time.time():
        sign_in_again("Your Google sign-in has expired.")

    google_id_token = st.user.tokens.get("id")
    if not google_id_token:
        st.error('Sign-in is misconfigured: set expose_tokens = "id" under [auth].')
        if st.button("Sign out"):
            sign_out()
        st.stop()
    try:
        session = get_firebase().sign_in_with_google(google_id_token, get_config().app_url)
    except FirebaseAuthError as exc:
        if exc.needs_reauth:
            sign_in_again("Your Google sign-in could not be used. Please sign in again.")
        st.error(f"Firebase sign-in failed ({exc.code}). Try again shortly.")
        if st.button("Sign out"):
            sign_out()
        st.stop()
    st.session_state[K_FIREBASE] = session
    return session


def render_sidebar(session: FirebaseSession) -> None:
    with st.sidebar:
        st.markdown(f"Signed in as **{p.md_escape(session.email or 'Google user')}**")
        access = valid_google_access(st.session_state)
        if access:
            st.caption(f"Google Cloud connected ({access.minutes_left()} min left)")
        if st.button("Sign out", width="stretch"):
            sign_out()
        st.divider()
        st.caption(
            "Your tokens and results stay in this session's server memory only and are "
            "cleared when you sign out. Nothing is written to disk."
        )


def render_vertex_access(cfg: FrontendConfig) -> tuple[str, str]:
    st.markdown("**Google Cloud for Vertex AI**")
    st.caption(
        "Vertex AI runs in your own Google Cloud project, billed to you. It needs the "
        "Vertex AI API enabled and the Vertex AI User role (roles/aiplatform.user)."
    )
    col_project, col_location = st.columns(2)
    project_id = col_project.text_input("Project ID", key="vertex_project")
    location = col_location.text_input(
        "Region", value=cfg.vertex_default_location, key="vertex_location"
    )

    access = valid_google_access(st.session_state)
    if access:
        col_status, col_button = st.columns([3, 1])
        col_status.success(f"Connected. Access expires in {access.minutes_left()} min.")
        if col_button.button("Disconnect"):
            st.session_state.pop(K_GOOGLE, None)
            st.rerun()
        return project_id, location

    pending = st.session_state.get(K_PENDING)
    if isinstance(pending, PendingGoogleSignIn) and not pending.is_expired():
        st.link_button("Open Google consent (new tab)", pending.authorization_url, type="primary")
        st.caption("Approve access in the new tab, then come back here.")
        poll_google_sign_in()
        if st.button("Cancel"):
            drop_pending_sign_in(st.session_state, get_handoff())
            st.rerun()
        return project_id, location

    drop_pending_sign_in(st.session_state, get_handoff())
    if st.button("Connect Google Cloud"):
        try:
            started = get_api().start_google_oauth(firebase_token(), cfg.oauth_redirect_uri)
        except ApiError as exc:
            handle_api_error(exc)
        else:
            get_handoff().register(started.state, started.expires_in)
            st.session_state[K_PENDING] = PendingGoogleSignIn(
                authorization_url=started.authorization_url,
                state=started.state,
                code_verifier=started.code_verifier,
                expires_at=time.time() + started.expires_in,
            )
            st.rerun()
    return project_id, location


@st.fragment(run_every=2)
def poll_google_sign_in() -> None:
    """Every 2 s, check whether the consent tab has handed back Google's answer."""
    pending = st.session_state.get(K_PENDING)
    if not isinstance(pending, PendingGoogleSignIn):
        return
    if pending.is_expired():
        drop_pending_sign_in(st.session_state, get_handoff())
        st.session_state[K_NOTICE] = "The Google sign-in timed out. Connect again."
        st.rerun(scope="app")
    redirect = get_handoff().take(pending.state)
    if redirect is None:
        st.caption("Waiting for Google…")
        return

    st.session_state.pop(K_PENDING, None)
    try:
        token = get_api().finish_google_oauth(
            firebase_token(),
            state=pending.state,
            code_verifier=pending.code_verifier,
            redirect_uri=get_config().oauth_redirect_uri,
            code=redirect.code,
            error=redirect.error,
        )
    except ApiError as exc:
        st.session_state[K_NOTICE] = p.describe_error(exc)[0]
    else:
        st.session_state[K_GOOGLE] = GoogleAccess(
            access_token=token.access_token,
            expires_at=time.time() + token.expires_in,
            scope=token.scope,
        )
    st.rerun(scope="app")


def render_analysis_form(cfg: FrontendConfig) -> None:
    st.title("sudohire")
    st.caption("See your skills. Understand your fit. Improve your future.")

    if notice := st.session_state.pop(K_NOTICE, None):
        st.warning(p.md_escape(notice))

    provider = st.radio(
        "AI provider",
        PROVIDERS,
        format_func=lambda name: p.PROVIDER_LABELS[name],
        horizontal=True,
        key="provider",
    )
    st.info(p.privacy_notice(provider))

    project_id = location = ""
    if provider == "vertex_ai":
        project_id, location = render_vertex_access(cfg)

    with st.form("analysis"):
        upload = st.file_uploader(
            f"Resume (PDF, up to {cfg.max_resume_size_mb} MB)",
            type=["pdf"],
            max_upload_size=cfg.max_resume_size_mb,
        )
        jd_text = st.text_area(
            "Job description", height=260, max_chars=cfg.max_jd_length, key="jd_text"
        )
        consent = st.checkbox(
            f"I understand my resume and this job description will be sent to "
            f"{p.PROVIDER_LABELS[provider]} for this analysis."
        )
        submitted = st.form_submit_button("Analyze", type="primary")

    if submitted:
        run_analysis(cfg, provider, upload, jd_text, consent, project_id, location)

    result = st.session_state.get(K_RESULT)
    if result:
        render_dashboard(result["data"], result["provider"])


def run_analysis(cfg, provider, upload, jd_text, consent, project_id, location) -> None:
    errors: list[str] = []
    if upload is None:
        errors.append("Upload your resume as a PDF.")
        data = b""
    else:
        data = upload.getvalue()
        errors += validate_resume(upload.name, upload.type, data, cfg.max_resume_bytes)
    errors += validate_job_description(jd_text or "", cfg.max_jd_length)
    if not consent:
        errors.append("Confirm that your documents may be sent to the AI provider.")

    vertex = None
    if provider == "vertex_ai":
        errors += validate_vertex_target(project_id, location)
        access = valid_google_access(st.session_state)
        if access is None:
            errors.append("Connect Google Cloud first, so Vertex AI runs in your project.")
        else:
            vertex = VertexAccess(access.access_token, project_id.strip(), location.strip())

    if errors:
        for error in errors:
            st.error(error)
        return

    st.session_state.pop(K_RESULT, None)
    with st.spinner("Analyzing… this can take up to 30 seconds."):
        try:
            result = get_api().analyze(
                firebase_token(),
                resume_bytes=data,
                filename=upload.name,
                job_description=jd_text,
                provider=provider,
                vertex=vertex,
            )
        except ApiError as exc:
            handle_api_error(exc)
            return
    st.session_state[K_RESULT] = {"provider": provider, "data": result}


def main() -> None:
    try:
        cfg = get_config()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}. See frontend/.env.example.")
        st.stop()

    params = st.query_params
    if "state" in params and ("code" in params or "error" in params):
        render_oauth_return()
        st.stop()

    render_health_badge(cfg)

    # is_logged_in is absent until [auth] is configured.
    if not st.user.get("is_logged_in", False):
        render_landing()
        st.stop()

    session = ensure_firebase_session()
    render_sidebar(session)
    render_analysis_form(cfg)


main()
