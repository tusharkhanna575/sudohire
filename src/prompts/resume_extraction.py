"""Prompt that turns resume text into a structured ResumeProfile.

The skills engine already finds skills deterministically, so this prompt
extracts only what keyword matching cannot structure: roles, projects,
education and certifications. It copies; it does not interpret or improve.
"""

from prompts.system import PromptSpec, build_system_prompt, new_boundary, wrap_untrusted
from schemas.llm_outputs import ResumeProfile

NAME = "resume_extraction"

TASK_RULES = """\
- Extract the candidate's work experience, projects, education and certifications from \
the RESUME block into the output schema.
- Copy text as written. Experience highlights must be verbatim bullets from the resume.
- Leave a field null or a list empty when the resume does not state it. Do not guess \
organizations, dates, technologies or degrees.
- Do not extract personal contact details (email, phone, address, links).
- Do not rate, rank or summarise the candidate.
"""


def build_resume_extraction_prompt(resume_text: str) -> PromptSpec[ResumeProfile]:
    boundary = new_boundary()
    user = (
        "Extract the structured profile from this resume.\n\n"
        f"{wrap_untrusted(resume_text, 'RESUME', boundary)}\n\n"
        "Reply with the JSON object only."
    )
    return PromptSpec(
        name=NAME,
        system=build_system_prompt(TASK_RULES, ResumeProfile),
        user=user,
        output_model=ResumeProfile,
    )
