"""Structured outputs the LLM must return, one model per prompt.

Every model forbids extra keys, so a reply that drifts from the schema fails
validation instead of slipping unknown data through. Quotes in `evidence`
fields must be copied verbatim from the resume; the prompts module checks
them against the resume text in Python before anything is used.

None of these models carries a score. Python computes the job-fit estimate;
the LLM only supplies a categorical rating and explanations.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

_SHORT = 300
_LONG = 1000


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --- resume_extraction -------------------------------------------------------


class ExperienceEntry(_StrictModel):
    title: str = Field(max_length=_SHORT)
    organization: str | None = Field(default=None, max_length=_SHORT)
    duration: str | None = Field(
        default=None,
        max_length=100,
        description="Dates exactly as written, e.g. 'Jan 2022 - Present'",
    )
    highlights: list[str] = Field(
        default_factory=list, max_length=15, description="Bullets copied verbatim from the resume"
    )


class ProjectEntry(_StrictModel):
    name: str = Field(max_length=_SHORT)
    description: str | None = Field(default=None, max_length=_LONG)
    technologies: list[str] = Field(default_factory=list, max_length=30)


class EducationEntry(_StrictModel):
    qualification: str = Field(max_length=_SHORT)
    institution: str | None = Field(default=None, max_length=_SHORT)
    year: str | None = Field(default=None, max_length=50)


class ResumeProfile(_StrictModel):
    """Facts stated in the resume. Nothing inferred, nothing added."""

    experience: list[ExperienceEntry] = Field(default_factory=list, max_length=30)
    projects: list[ProjectEntry] = Field(default_factory=list, max_length=30)
    education: list[EducationEntry] = Field(default_factory=list, max_length=15)
    certifications: list[str] = Field(default_factory=list, max_length=30)


# --- jd_extraction -----------------------------------------------------------


class Seniority(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    UNSPECIFIED = "unspecified"


class JobProfile(_StrictModel):
    """What the job description asks for, as stated."""

    title: str | None = Field(default=None, max_length=_SHORT)
    seniority: Seniority = Seniority.UNSPECIFIED
    min_years_experience: float | None = Field(default=None, ge=0, le=50)
    responsibilities: list[str] = Field(default_factory=list, max_length=30)
    education_requirement: str | None = Field(default=None, max_length=_SHORT)
    domain: str | None = Field(default=None, max_length=_SHORT)


# --- skills_analysis ---------------------------------------------------------


class RelevanceRating(str, Enum):
    """Categorical judgement. Python maps it to a fixed 0..1 value."""

    STRONG = "strong"
    PARTIAL = "partial"
    WEAK = "weak"
    NONE = "none"
    NOT_ASSESSABLE = "not_assessable"


class RelevanceAssessment(_StrictModel):
    rating: RelevanceRating
    rationale: str = Field(min_length=1, max_length=_LONG)
    evidence: list[str] = Field(
        default_factory=list, max_length=5, description="Verbatim resume quotes"
    )


class TransferableSkill(_StrictModel):
    missing_skill: str = Field(max_length=100, description="A missing JD skill from the facts")
    related_evidence: str = Field(max_length=_SHORT, description="Verbatim resume quote")
    explanation: str = Field(max_length=_LONG)


class SkillsInterpretation(_StrictModel):
    experience_relevance: RelevanceAssessment
    project_relevance: RelevanceAssessment
    education_relevance: RelevanceAssessment
    transferable_skills: list[TransferableSkill] = Field(default_factory=list, max_length=10)
    summary: str = Field(min_length=1, max_length=_LONG)


# --- resume_feedback ---------------------------------------------------------


class FeedbackPoint(_StrictModel):
    point: str = Field(min_length=1, max_length=_LONG)
    evidence: str | None = Field(default=None, max_length=_SHORT, description="Verbatim quote")


class MissingEvidence(_StrictModel):
    skill: str = Field(max_length=100)
    issue: str = Field(max_length=_LONG, description="Why the resume does not prove it")
    suggestion: str = Field(max_length=_LONG)


class BulletRewrite(_StrictModel):
    original: str = Field(min_length=1, max_length=_LONG, description="Verbatim resume bullet")
    rewritten: str = Field(min_length=1, max_length=_LONG)
    rationale: str = Field(max_length=_LONG)
    placeholders: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Bracketed gaps like [X%] the user must fill with real figures",
    )


class ResumeFeedback(_StrictModel):
    strengths: list[FeedbackPoint] = Field(default_factory=list, max_length=8)
    weaknesses: list[FeedbackPoint] = Field(default_factory=list, max_length=8)
    missing_evidence: list[MissingEvidence] = Field(default_factory=list, max_length=10)
    suggestions: list[str] = Field(default_factory=list, max_length=10)
    bullet_rewrites: list[BulletRewrite] = Field(default_factory=list, max_length=8)
