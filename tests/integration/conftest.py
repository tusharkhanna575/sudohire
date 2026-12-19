"""Shared fixtures for analysis tests: in-memory PDFs and a scripted FakeProvider.

Every document is synthetic and every LLM reply is scripted, so no real
resume is used and nothing goes over the network.
"""

import json

import pymupdf
import pytest

from core.config import Settings
from providers.base import GenerationRequest, ProviderName
from providers.factory import ProviderFactory
from providers.fake import FakeProvider
from services.analysis_service import AnalysisService

RESUME_TEXT = (
    "Jane Doe - Python Backend Developer\n"
    "Experience: Software Engineer at Acme Corp\n"
    "- Built REST APIs with Python and FastAPI on AWS Lambda\n"
    "- Maintained PostgreSQL schemas for billing data\n"
    "Education: B.Tech Computer Science"
)

JD_TEXT = (
    "Backend Engineer\n"
    "Requirements:\n"
    "- 3+ years of Python and FastAPI\n"
    "- Experience with AWS and Docker\n"
    "- Kubernetes is a plus\n"
    "Responsibilities: design and build scalable REST APIs for our platform."
)

REAL_BULLET = "Built REST APIs with Python and FastAPI on AWS Lambda"

RESUME_REPLY = {
    "experience": [
        {
            "title": "Software Engineer",
            "organization": "Acme Corp",
            "duration": None,
            "highlights": [REAL_BULLET],
        }
    ],
    "projects": [],
    "education": [{"qualification": "B.Tech Computer Science", "institution": None, "year": None}],
    "certifications": [],
}

JD_REPLY = {
    "title": "Backend Engineer",
    "seniority": "mid",
    "min_years_experience": 3,
    "responsibilities": ["design and build scalable REST APIs"],
    "education_requirement": None,
    "domain": None,
}

SKILLS_REPLY = {
    "experience_relevance": {
        "rating": "strong",
        "rationale": "Backend API work in Python matches the role.",
        "evidence": [REAL_BULLET, "Led a team of 40 engineers"],
    },
    "project_relevance": {
        "rating": "not_assessable",
        "rationale": "The resume lists no projects.",
        "evidence": [],
    },
    "education_relevance": {
        "rating": "partial",
        "rationale": "A degree is listed, but the evidence quote is invented.",
        "evidence": ["PhD in Machine Learning"],
    },
    "transferable_skills": [
        {
            "missing_skill": "Docker",
            "related_evidence": REAL_BULLET,
            "explanation": "Serverless deployment experience is related to containers.",
        },
        {
            "missing_skill": "Python",
            "related_evidence": REAL_BULLET,
            "explanation": "Python is not missing, so this note must be dropped.",
        },
    ],
    "summary": "Good backend fit; Docker and Kubernetes are not shown.",
}

FEEDBACK_REPLY = {
    "strengths": [
        {"point": "Builds Python APIs.", "evidence": REAL_BULLET},
        {"point": "Leads large teams.", "evidence": "Managed 40 engineers"},
    ],
    "weaknesses": [{"point": "No Docker experience is shown.", "evidence": None}],
    "missing_evidence": [
        {"skill": "AWS", "issue": "Only Lambda is named.", "suggestion": "Say which AWS services."}
    ],
    "suggestions": ["Name the AWS services you used.", "Raise your ATS score with keywords."],
    "bullet_rewrites": [
        {
            "original": REAL_BULLET,
            "rewritten": "Designed and built REST APIs in Python and FastAPI on AWS Lambda, "
            "serving [N users]",
            "rationale": "Leads with the action.",
            "placeholders": ["[N users]"],
        },
        {
            "original": REAL_BULLET,
            "rewritten": "Built REST APIs with Python and FastAPI on AWS Lambda, cutting cost 40%",
            "rationale": "Adds an invented metric, so it must be dropped.",
            "placeholders": [],
        },
    ],
}

DEFAULT_REPLIES = {
    "resume_extraction": RESUME_REPLY,
    "jd_extraction": JD_REPLY,
    "skills_analysis": SKILLS_REPLY,
    "resume_feedback": FEEDBACK_REPLY,
}


def make_pdf(text: str = RESUME_TEXT) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def scripted_provider(overrides: dict | None = None) -> FakeProvider:
    """FakeProvider that answers by prompt name.

    An override may be a dict (sent as JSON), a str (sent raw), an exception
    (raised) or a no-argument callable returning the raw reply, which is how
    tests simulate slow calls.
    """
    replies = {**DEFAULT_REPLIES, **(overrides or {})}

    def answer(request: GenerationRequest) -> str:
        reply = replies[request.purpose]
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return reply()
        return reply if isinstance(reply, str) else json.dumps(reply)

    return FakeProvider([answer])


def fake_factory(provider: FakeProvider, seen_contexts: list | None = None) -> ProviderFactory:
    """Factory whose builders all return `provider`, recording each ProviderContext."""

    def build(context):
        if seen_contexts is not None:
            seen_contexts.append(context)
        return provider

    return ProviderFactory(
        {ProviderName.BEDROCK: build, ProviderName.VERTEX_AI: build}, settings=Settings()
    )


def fast_settings(**overrides) -> Settings:
    values = {
        "analysis_time_budget_seconds": 5.0,
        "llm_call_timeout_seconds": 2.0,
        "feedback_reserve_seconds": 1.0,
        "min_llm_call_seconds": 0.2,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def make_service():
    def _make(overrides: dict | None = None, settings: Settings | None = None):
        provider = scripted_provider(overrides)
        service = AnalysisService(fake_factory(provider), settings=settings or fast_settings())
        return service, provider

    return _make
