"""Prompt builders for every LLM call, and the checks applied to their replies.

Each builder returns a PromptSpec (system message, user message and the
Pydantic model the reply must match). Documents are wrapped as untrusted
data. Python does matching and scoring; prompts only ask for extraction,
interpretation and feedback.
"""

from prompts.jd_extraction import build_jd_extraction_prompt
from prompts.resume_extraction import build_resume_extraction_prompt
from prompts.resume_feedback import build_resume_feedback_prompt, verify_feedback
from prompts.skills_analysis import (
    build_skills_analysis_prompt,
    to_component_signals,
    verified_transferable_skills,
)
from prompts.system import PROMPT_VERSION, PromptSpec

__all__ = [
    "PROMPT_VERSION",
    "PromptSpec",
    "build_jd_extraction_prompt",
    "build_resume_extraction_prompt",
    "build_resume_feedback_prompt",
    "build_skills_analysis_prompt",
    "to_component_signals",
    "verified_transferable_skills",
    "verify_feedback",
]
