"""sudohire Streamlit frontend.

Run from the frontend folder (so Streamlit finds .streamlit/ and .env):

    cd frontend && streamlit run app.py

Flow:
1. "Sign in with Google" (st.login, OpenID Connect) is the only sign-in. The
   same consent grants Vertex AI access and read-only project listing
   (scopes in .streamlit/secrets.toml). Google's ID token is exchanged for a
   Firebase ID token (sudohire_ui.firebase_auth), which every API call sends
   as ``Authorization: Bearer``. Google's access token stays in st.user.tokens.
2. Vertex AI sets itself up: the API lists the user's Google Cloud projects
   and picks the newest one that can run Gemini (POST
   /providers/vertex_ai/setup). The user types no project id or region.
3. Upload a resume PDF, paste a job description, analyze.
4. The dashboard shows the job-fit estimate and everything behind it.

Tokens and the result live in Streamlit's server memory (st.user and
st.session_state, per browser session). Nothing is logged or written to disk.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from sudohire_ui import presenters as p
from sudohire_ui.api_client import ApiError, SudohireApiClient, VertexAccess
from sudohire_ui.config import ConfigError, FrontendConfig
from sudohire_ui.firebase_auth import FirebaseAuthClient, FirebaseAuthError, FirebaseSession
from sudohire_ui.health import BADGE_CSS, badge_html, check_health
from sudohire_ui.session import (
    K_FIREBASE,
    K_NOTICE,
    K_PROVIDERS,
    K_RESULT,
    K_VERTEX,
    VertexState,
    clear_session,
    current_vertex,
)
from sudohire_ui.sign_in import MISSING_ACCESS_MESSAGES, OLD_SIGN_IN, missing_access_reason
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


# --- shared, process-wide objects (no user data) ---------------------------------


@st.cache_resource
def get_config() -> FrontendConfig:
    return FrontendConfig.from_env()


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
    clear_session(st.session_state)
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
        st.session_state.pop(K_VERTEX, None)
    st.error(p.md_escape(message))


def google_access_token() -> str | None:
    """Google's access token from sign-in (Vertex AI + project listing scopes)."""
    token = st.user.tokens.get("access")
    return token if isinstance(token, str) and token else None


def explain_missing_access() -> None:
    """Say why the sign-in has no access token. Signing in again fixes only one cause."""
    auth = st.secrets.get("auth", {}) if auth_configured() else {}
    changed_at = max(
        (os.path.getmtime(f) for f in st.get_option("secrets.files") if os.path.isfile(f)),
        default=None,
    )
    reason = missing_access_reason(auth.get("expose_tokens"), st.user.get("iat"), changed_at)
    if reason == OLD_SIGN_IN:
        sign_in_again(MISSING_ACCESS_MESSAGES[reason])
    st.error(MISSING_ACCESS_MESSAGES[reason])
    if st.button("Sign out", key="sign_out_missing_access"):
        sign_out()
    st.stop()


def render_health_badge(cfg: FrontendConfig) -> None:
    """The API status pill at the top right, refreshed every HEALTH_POLL_SECONDS."""
    st.markdown(BADGE_CSS, unsafe_allow_html=True)
    interval = cfg.health_poll_seconds or None

    @st.fragment(run_every=interval)
    def badge() -> None:
        st.markdown(badge_html(check_health(get_health_api())), unsafe_allow_html=True)

    badge()


# --- pages ------------------------------------------------------------------------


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
            "Sign-in is not configured. From the repo root, run "
            "`python scripts/setup_local.py`, then restart Streamlit."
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
        st.error(
            'Sign-in is misconfigured: expose_tokens under [auth] must be ["id", "access"]. '
            "From the repo root, run `python scripts/setup_local.py`, then sign out and in again."
        )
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
        vertex = current_vertex(st.session_state)
        if vertex and vertex.project_id:
            st.caption(
                f"Vertex AI project: `{vertex.project_id}` "
                f"({vertex.minutes_left()} min of Google access left)"
            )
        if st.button("Sign out", width="stretch"):
            sign_out()
        st.divider()
        st.caption(
            "Your tokens and results stay in this session's server memory only and are "
            "cleared when you sign out. Nothing is written to disk."
        )


def enabled_providers() -> tuple[list[str], str]:
    """The providers the API offers (asked once per session), default first."""
    cached = st.session_state.get(K_PROVIDERS)
    if cached:
        return cached
    try:
        cached = get_api().providers(firebase_token())
    except ApiError as exc:
        handle_api_error(exc)
        st.stop()
    st.session_state[K_PROVIDERS] = cached
    return cached


def ensure_vertex() -> VertexState | None:
    """Find the user's Vertex AI project once per sign-in, with no input from them."""
    vertex = current_vertex(st.session_state)
    if vertex is not None:
        return vertex
    token = google_access_token()
    if token is None:
        explain_missing_access()
    with st.spinner("Finding your Google Cloud project for Vertex AI…"):
        try:
            setup = get_api().setup_vertex(firebase_token(), token)
        except ApiError as exc:
            message, action = p.describe_error(exc)
            if action == p.ACTION_GOOGLE_SIGN_IN:
                sign_in_again(message)
            st.error(p.md_escape(message))
            return None
    vertex = VertexState.from_setup(setup)
    st.session_state[K_VERTEX] = vertex
    return vertex


def render_vertex_status(vertex: VertexState | None) -> None:
    """One line when it works; the reason and the fix links when it does not."""
    if vertex is None:
        if st.button("Try again"):
            st.rerun()
        return
    setup = vertex.setup
    if vertex.project_id:
        ready = setup.ready_projects
        chosen = next(p for p in ready if p.project_id == vertex.project_id)
        col_status, col_switch = st.columns([4, 1], vertical_alignment="center")
        col_status.success(
            f"Vertex AI is ready in **{p.md_escape(chosen.display_name)}** "
            f"(`{chosen.project_id}`, {setup.location} region). "
            "Billed to your Google Cloud.",
            icon=":material/check_circle:",
        )
        if len(ready) > 1:
            with col_switch.popover("Switch project"):
                picked = st.radio(
                    "Projects that can run Vertex AI",
                    [p.project_id for p in ready],
                    index=[p.project_id for p in ready].index(vertex.project_id),
                    format_func=lambda pid: next(
                        f"{x.display_name} ({x.project_id})" for x in ready if x.project_id == pid
                    ),
                )
                if picked != vertex.project_id:
                    st.session_state[K_VERTEX] = vertex.with_project(picked)
                    st.rerun()
        return

    st.warning(p.vertex_problem(setup.problem), icon=":material/cloud_off:")
    if setup.fix_url:
        st.link_button("Create a Google Cloud project", setup.fix_url)
    for project in setup.projects:
        line = (
            f"- **{p.md_escape(project.display_name)}** (`{project.project_id}`): "
            f"{p.PROJECT_STATUS_LABELS.get(project.status, 'not usable')}"
        )
        if project.fix_url:
            line += f" · [{p.PROJECT_FIX_LABELS[project.status]}]({project.fix_url})"
        st.markdown(line)
    if setup.problem == "cannot_list_projects":
        if st.button("Sign in again", type="primary"):
            sign_out()
    elif st.button("Check again"):
        st.session_state.pop(K_VERTEX, None)
        st.rerun()


def render_analysis_form(cfg: FrontendConfig) -> None:
    st.title("sudohire")
    st.caption("See your skills. Understand your fit. Improve your future.")

    if notice := st.session_state.pop(K_NOTICE, None):
        st.warning(p.md_escape(notice))

    providers, default = enabled_providers()
    if len(providers) > 1:
        provider = st.radio(
            "AI provider",
            providers,
            index=providers.index(default),
            format_func=lambda name: p.PROVIDER_LABELS[name],
            horizontal=True,
            key="provider",
        )
    else:
        provider = providers[0]
    st.info(p.privacy_notice(provider))

    vertex = None
    if provider == "vertex_ai":
        vertex = ensure_vertex()
        render_vertex_status(vertex)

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
        run_analysis(cfg, provider, upload, jd_text, consent, vertex)

    result = st.session_state.get(K_RESULT)
    if result:
        render_dashboard(result["data"], result["provider"])


def run_analysis(cfg, provider, upload, jd_text, consent, vertex_state) -> None:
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
        token = google_access_token()
        if vertex_state is None or not vertex_state.project_id or token is None:
            errors.append("Vertex AI has no usable Google Cloud project yet (see above).")
        else:
            location = vertex_state.setup.location
            errors += validate_vertex_target(vertex_state.project_id, location)
            vertex = VertexAccess(token, vertex_state.project_id, location)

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
        st.error(
            f"Configuration error: {exc}. "
            "From the repo root, run `python scripts/setup_local.py`, then restart Streamlit."
        )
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
