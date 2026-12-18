"""Schemas for the deterministic skills engine.

These models describe what the skills engine extracts, how resume skills
match job description requirements, and how the explainable job-fit
estimate is built. The estimate is NOT an ATS score.
"""

from enum import Enum

from pydantic import BaseModel, Field, model_validator

FIT_SCORE_DISCLAIMER = (
    "This is an explainable job-fit estimate built from illustrative weights. "
    "It is not an ATS score and does not predict any employer's screening outcome."
)


class SkillCategory(str, Enum):
    LANGUAGE = "language"
    FRAMEWORK = "framework"
    CLOUD = "cloud"
    DATABASE = "database"
    DEVOPS = "devops"
    DATA_AI = "data_ai"
    TOOL = "tool"
    PRACTICE = "practice"


class RequirementLevel(str, Enum):
    REQUIRED = "required"
    PREFERRED = "preferred"


class SkillMention(BaseModel):
    """One canonical skill found in a text, with the evidence that found it."""

    name: str = Field(description="Canonical skill name from the taxonomy")
    category: SkillCategory
    aliases_found: list[str] = Field(
        description="Distinct surface forms seen in the text, lowercased and sorted"
    )
    occurrences: int = Field(ge=1)


class ExtractedSkills(BaseModel):
    """Deduplicated skills found in one document, sorted by canonical name."""

    skills: list[SkillMention] = Field(default_factory=list)

    @property
    def names(self) -> set[str]:
        return {skill.name for skill in self.skills}

    def get(self, name: str) -> SkillMention | None:
        return next((s for s in self.skills if s.name == name), None)


class SkillRequirement(BaseModel):
    """A skill the job description asks for, and how strongly."""

    name: str
    category: SkillCategory
    level: RequirementLevel


class MatchedSkill(BaseModel):
    name: str
    category: SkillCategory
    level: RequirementLevel
    resume_evidence: list[str] = Field(
        description="Surface forms in the resume that prove the match"
    )
    implied_by: list[str] = Field(
        default_factory=list,
        description="More specific resume skills that prove this one, e.g. AWS Lambda for AWS",
    )


class SkillMatchResult(BaseModel):
    matched_required: list[MatchedSkill] = Field(default_factory=list)
    matched_preferred: list[MatchedSkill] = Field(default_factory=list)
    missing_required: list[SkillRequirement] = Field(default_factory=list)
    missing_preferred: list[SkillRequirement] = Field(default_factory=list)
    additional: list[SkillMention] = Field(
        default_factory=list,
        description="Resume skills the job description does not mention",
    )


class KeywordCoverage(BaseModel):
    """How many of the job description's most frequent keywords the resume uses."""

    score: float = Field(ge=0.0, le=1.0)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)


class ComponentSignal(BaseModel):
    """A 0..1 sub-score supplied from outside the skills engine, with its reason.

    Used for experience, project and education relevance, which need context
    (for example structured LLM extraction) that keyword matching cannot give.
    """

    score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)


class ScoringWeights(BaseModel):
    """Illustrative weights. They are not an industry standard."""

    required_skills: float = Field(default=0.35, ge=0.0, le=1.0)
    experience_relevance: float = Field(default=0.25, ge=0.0, le=1.0)
    project_relevance: float = Field(default=0.20, ge=0.0, le=1.0)
    education: float = Field(default=0.10, ge=0.0, le=1.0)
    keyword_coverage: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "ScoringWeights":
        total = (
            self.required_skills
            + self.experience_relevance
            + self.project_relevance
            + self.education
            + self.keyword_coverage
        )
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.4f}")
        return self


class ScoreComponent(BaseModel):
    name: str
    weight: float = Field(description="Configured weight, before redistribution")
    effective_weight: float = Field(
        description="Weight actually applied after redistributing unevaluated components"
    )
    evaluated: bool
    raw_score: float | None = Field(default=None, description="0..1, None if not evaluated")
    points: float = Field(description="Contribution to the 0..100 estimate")
    explanation: str


class FitScore(BaseModel):
    """Explainable job-fit estimate. Never present this as an ATS score."""

    estimate: float = Field(ge=0.0, le=100.0, description="Job-fit estimate, 0..100")
    components: list[ScoreComponent]
    disclaimer: str = FIT_SCORE_DISCLAIMER
