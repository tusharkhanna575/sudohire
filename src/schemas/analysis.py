"""Response schema for POST /api/v1/analysis.

The result combines deterministic output from the skills engine (matched,
missing and additional skills, the job-fit estimate) with LLM output that has
already been validated and checked for truthfulness (profiles,
interpretation, feedback). Nothing here is stored: the result is built in
memory and returned once.

The estimate is an explainable job-fit estimate, never an ATS score.
"""

from pydantic import BaseModel, Field

from schemas.llm_outputs import (
    BulletRewrite,
    FeedbackPoint,
    JobProfile,
    MissingEvidence,
    RelevanceAssessment,
    ResumeProfile,
    TransferableSkill,
)
from schemas.skills import FitScore, KeywordCoverage, SkillCategory, SkillMatchResult

PRIVACY_NOTICE = (
    "Your resume and the job description were sent to the selected AI provider for this "
    "analysis. sudohire does not store them, the result or your credentials."
)


class CategoryScore(BaseModel):
    """Share of the job description's skills in one category that the resume proves."""

    category: SkillCategory
    matched: int = Field(ge=0)
    total: int = Field(ge=1)
    score: float = Field(ge=0.0, le=1.0)


class Interpretation(BaseModel):
    """LLM reading of the fit. Ratings without real resume quotes were not scored."""

    experience_relevance: RelevanceAssessment
    project_relevance: RelevanceAssessment
    education_relevance: RelevanceAssessment
    transferable_skills: list[TransferableSkill] = Field(default_factory=list)
    summary: str


class Feedback(BaseModel):
    """Feedback that passed the truthfulness checks in prompts.resume_feedback."""

    strengths: list[FeedbackPoint] = Field(default_factory=list)
    weaknesses: list[FeedbackPoint] = Field(default_factory=list)
    missing_evidence: list[MissingEvidence] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    bullet_rewrites: list[BulletRewrite] = Field(default_factory=list)


class AnalysisWarning(BaseModel):
    """A pipeline stage that did not complete. The rest of the result still stands."""

    stage: str
    code: str
    message: str


class AnalysisMetadata(BaseModel):
    """Counts and timings for the request. No content."""

    provider: str
    model: str
    prompt_version: str
    page_count: int
    llm_calls: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0)


class AnalysisResponse(BaseModel):
    """Everything the dashboard shows for one analysis."""

    success: bool = True
    job_fit: FitScore = Field(description="Explainable job-fit estimate. Not an ATS score.")
    skills: SkillMatchResult = Field(
        description="Deterministic skill match. Every matched skill has resume evidence."
    )
    category_scores: list[CategoryScore] = Field(default_factory=list)
    keyword_coverage: KeywordCoverage | None = None
    resume_profile: ResumeProfile | None = None
    job_profile: JobProfile | None = None
    interpretation: Interpretation | None = None
    feedback: Feedback | None = None
    warnings: list[AnalysisWarning] = Field(default_factory=list)
    metadata: AnalysisMetadata
    privacy_notice: str = PRIVACY_NOTICE
