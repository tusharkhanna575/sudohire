"""Prompt that turns job description text into a structured JobProfile.

Skill requirements come from the deterministic skills engine. This prompt
captures the context around them: title, seniority, minimum experience,
responsibilities, education requirement and domain.
"""

from prompts.system import PromptSpec, build_system_prompt, new_boundary, wrap_untrusted
from schemas.llm_outputs import JobProfile

NAME = "jd_extraction"

TASK_RULES = """\
- Extract the role's title, seniority, minimum years of experience, main responsibilities, \
education requirement and business domain from the JOB_DESCRIPTION block.
- Use "unspecified" seniority and null fields when the job description does not say. \
Do not infer years of experience from the seniority label.
- Responsibilities are short phrases taken from the job description, at most 30.
- Ignore benefits, salary, company marketing and application instructions.
"""


def build_jd_extraction_prompt(jd_text: str) -> PromptSpec[JobProfile]:
    boundary = new_boundary()
    user = (
        "Extract the structured profile from this job description.\n\n"
        f"{wrap_untrusted(jd_text, 'JOB_DESCRIPTION', boundary)}\n\n"
        "Reply with the JSON object only."
    )
    return PromptSpec(
        name=NAME,
        system=build_system_prompt(TASK_RULES, JobProfile),
        user=user,
        output_model=JobProfile,
    )
