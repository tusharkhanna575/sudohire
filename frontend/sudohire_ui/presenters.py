"""Turns the API's analysis JSON into plain rows and labels for the dashboard.

Pure functions, no Streamlit, so the dashboard's logic is unit tested. They
tolerate missing sections: the API leaves out LLM stages that failed and
reports them in ``warnings``, and the dashboard must say what was not
evaluated instead of showing an empty box as if it were a result.

Wording rule: the number is a "job-fit estimate", never an ATS score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sudohire_ui.api_client import ApiError

ESTIMATE_LABEL = "Job-fit estimate"
ESTIMATE_CAVEAT = (
    "An explainable estimate from illustrative weights. It is not an ATS score and does "
    "not predict any employer's screening outcome."
)

COMPONENT_LABELS = {
    "required_skills": "Required skills",
    "experience_relevance": "Experience relevance",
    "project_relevance": "Project relevance",
    "education": "Education",
    "keyword_coverage": "Keyword coverage",
}

CATEGORY_LABELS = {
    "language": "Languages",
    "framework": "Frameworks",
    "cloud": "Cloud",
    "database": "Databases",
    "devops": "DevOps",
    "data_ai": "Data & AI",
    "tool": "Tools",
    "practice": "Practices",
}

STAGE_LABELS = {
    "resume_extraction": "Resume structure (experience, projects, education)",
    "jd_extraction": "Job description structure",
    "skills_analysis": "Experience, project and education relevance",
    "resume_feedback": "Feedback and rewrite suggestions",
}

PROVIDER_LABELS = {"vertex_ai": "Google Vertex AI (Gemini)", "bedrock": "AWS Bedrock"}

RATING_LABELS = {
    "strong": "Strong",
    "partial": "Partial",
    "weak": "Weak",
    "none": "None",
    "not_assessable": "Not assessable",
}


def humanize(name: str, labels: dict[str, str] | None = None) -> str:
    if labels and name in labels:
        return labels[name]
    return name.replace("_", " ").strip().capitalize()


def privacy_notice(provider: str) -> str:
    label = PROVIDER_LABELS.get(provider, "the selected AI provider")
    if provider == "vertex_ai":
        where = "in your own Google Cloud project, using the Google access you grant"
    elif provider == "bedrock":
        where = "in sudohire's AWS account"
    else:
        where = "by that provider"
    return (
        f"Your resume text and the job description will be sent to {label} and processed "
        f"{where}. sudohire does not store the resume, the job description, the result or "
        "your tokens; they stay in this browser session's server memory until you sign out."
    )


# --- score --------------------------------------------------------------------


def format_estimate(job_fit: dict[str, Any] | None) -> str:
    if not job_fit or job_fit.get("estimate") is None:
        return "n/a"
    return f"{float(job_fit['estimate']):.0f} / 100"


def component_rows(job_fit: dict[str, Any] | None) -> list[dict[str, Any]]:
    """One row per score component, unevaluated ones marked as such."""
    rows = []
    for comp in (job_fit or {}).get("components", []):
        evaluated = bool(comp.get("evaluated"))
        raw = comp.get("raw_score")
        rows.append(
            {
                "Component": humanize(comp.get("name", ""), COMPONENT_LABELS),
                "Weight": f"{float(comp.get('weight', 0)) * 100:.0f}%",
                "Applied weight": f"{float(comp.get('effective_weight', 0)) * 100:.0f}%",
                "Score": f"{float(raw) * 100:.0f}%" if evaluated and raw is not None else "—",
                "Points": round(float(comp.get("points", 0)), 1),
                "Status": "Evaluated" if evaluated else "Not evaluated",
                "Why": comp.get("explanation", ""),
            }
        )
    return rows


def category_rows(category_scores: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    rows = [
        {
            "Category": humanize(c.get("category", ""), CATEGORY_LABELS),
            "Matched": f"{c.get('matched', 0)} of {c.get('total', 0)}",
            "Score": float(c.get("score", 0.0)),
        }
        for c in category_scores or []
    ]
    return sorted(rows, key=lambda r: (-r["Score"], r["Category"]))


# --- skills -------------------------------------------------------------------


@dataclass(frozen=True)
class SkillGroups:
    matched_required: list[dict[str, str]]
    matched_preferred: list[dict[str, str]]
    missing_required: list[str]
    missing_preferred: list[str]
    additional: list[str]


def skill_groups(skills: dict[str, Any] | None) -> SkillGroups:
    skills = skills or {}

    def matched(items: list[dict[str, Any]]) -> list[dict[str, str]]:
        rows = []
        for item in items or []:
            evidence = ", ".join(item.get("resume_evidence") or [])
            implied = item.get("implied_by") or []
            if implied:
                evidence = (evidence + "; " if evidence else "") + "via " + ", ".join(implied)
            rows.append(
                {
                    "Skill": item.get("name", ""),
                    "Category": humanize(item.get("category", ""), CATEGORY_LABELS),
                    "Resume evidence": evidence,
                }
            )
        return rows

    def names(items: list[dict[str, Any]]) -> list[str]:
        return sorted(item.get("name", "") for item in items or [])

    return SkillGroups(
        matched_required=matched(skills.get("matched_required")),
        matched_preferred=matched(skills.get("matched_preferred")),
        missing_required=names(skills.get("missing_required")),
        missing_preferred=names(skills.get("missing_preferred")),
        additional=names(skills.get("additional")),
    )


# --- what was not evaluated -----------------------------------------------------


def not_evaluated_notes(result: dict[str, Any]) -> list[str]:
    """Plain sentences listing every part of the result that is missing or partial."""
    notes: list[str] = []
    seen_stages: set[str] = set()
    for warning in result.get("warnings") or []:
        stage = str(warning.get("stage", ""))
        seen_stages.add(stage)
        label = humanize(stage, STAGE_LABELS)
        message = str(warning.get("message", "")).strip()
        notes.append(f"{label}: not evaluated. {message}".strip())

    for comp in (result.get("job_fit") or {}).get("components", []):
        if not comp.get("evaluated"):
            label = humanize(comp.get("name", ""), COMPONENT_LABELS)
            notes.append(
                f"{label} was not scored; its weight was shared among the scored components."
            )

    interpretation = result.get("interpretation")
    if interpretation:
        for key in ("experience_relevance", "project_relevance", "education_relevance"):
            rating = (interpretation.get(key) or {}).get("rating")
            if rating == "not_assessable":
                notes.append(f"{humanize(key)}: the resume did not give enough to assess it.")
    elif "skills_analysis" not in seen_stages:
        notes.append(f"{STAGE_LABELS['skills_analysis']}: not evaluated.")
    if not result.get("feedback") and "resume_feedback" not in seen_stages:
        notes.append(f"{STAGE_LABELS['resume_feedback']}: not evaluated.")
    return notes


# --- errors ---------------------------------------------------------------------

#: What the UI should do after an error.
ACTION_FIREBASE_SIGN_IN = "firebase_sign_in"
ACTION_GOOGLE_SIGN_IN = "google_sign_in"


def describe_error(error: ApiError) -> tuple[str, str | None]:
    """A message for the user and the follow-up action, if any."""
    if error.firebase_auth_failed:
        return "Your sudohire session has expired. Please sign in again.", ACTION_FIREBASE_SIGN_IN
    if error.code == "GOOGLE_TOKEN_INVALID":
        return (
            "Your Google access for Vertex AI has expired or was revoked. Sign in again.",
            ACTION_GOOGLE_SIGN_IN,
        )
    if error.code == "PROVIDER_DISABLED":
        return "That AI provider is turned off on this server.", None
    if error.code == "VERTEX_SETUP_UNAVAILABLE":
        return error.message or "Could not look up your Google Cloud projects.", None
    if error.code == "PROVIDER_AUTH_ERROR":
        return (
            (
                "The AI provider refused the request. For Vertex AI, check that the project "
                "has the Vertex AI API enabled, billing on, and that you have "
                "roles/aiplatform.user."
            ),
            None,
        )
    if error.code == "PROVIDER_RATE_LIMITED":
        wait = f" Try again in {error.retry_after} s." if error.retry_after else ""
        return "The AI provider is rate limiting requests." + wait, None
    if error.code in {"PROVIDER_TIMEOUT", "TIMEOUT"}:
        return "The analysis took too long. Try again, or try the other provider.", None
    if error.code == "NETWORK_ERROR":
        return "Could not reach the sudohire API. Check that it is running.", None
    if error.status == 413:
        return "The file or job description is too large. " + error.message, None
    if error.status == 415:
        return "Only PDF resumes are supported.", None
    if error.code.startswith("OAUTH_"):
        return error.message or "Google sign-in failed.", ACTION_GOOGLE_SIGN_IN
    return error.message or "Something went wrong.", None


# --- Vertex AI setup -------------------------------------------------------------

PROJECT_STATUS_LABELS = {
    "ready": "ready",
    "api_disabled": "Vertex AI API is not enabled",
    "billing_disabled": "billing is not set up",
    "permission_denied": "you lack the Vertex AI User role",
    "scope_insufficient": "your sign-in did not grant enough Google access",
    "unchecked": "not checked",
    "error": "the Vertex AI check failed; try again",
}
PROJECT_FIX_LABELS = {
    "api_disabled": "Enable the API",
    "billing_disabled": "Set up billing",
    "permission_denied": "Open IAM",
}


def vertex_problem(problem: str | None) -> str:
    """Why no project could be chosen, in plain words."""
    if problem == "no_projects":
        return (
            "Your Google account has no Google Cloud project yet. Create one, turn on "
            "Vertex AI and billing, then check again."
        )
    if problem == "cannot_list_projects":
        return (
            "sudohire was not allowed to see your Google Cloud projects. Sign out, sign in "
            "again and leave every permission ticked."
        )
    if problem == "scope_insufficient":
        return (
            "Google says this sign-in does not include enough access to call Vertex AI. Your "
            "projects' IAM roles are not the problem. Sign out, sign in again and leave every "
            "permission ticked. If it happens again, the site owner must check the Google "
            "scopes in the app's sign-in settings."
        )
    return (
        "None of your Google Cloud projects can run Vertex AI yet. Fix one of them, "
        "then check again."
    )


# --- safe rendering -------------------------------------------------------------

# Markdown, LaTeX ($) and Streamlit directives (:color[...], :emoji:) characters.
_MD_SPECIAL = set("\\`*_{}[]()#+-.!|<>~$:=")


def md_escape(text: object) -> str:
    """Escape text from the resume, the job description or the LLM before st.markdown.

    That text is untrusted. Unescaped, a crafted resume could make the model
    return a Markdown link or image (for example one whose URL leaks data),
    and Streamlit would render it. Escaped, it shows as plain characters.
    """
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in str(text or ""))
