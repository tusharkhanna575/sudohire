
import re

from core.config import get_settings
from schemas.job_description import (
    JobDescriptionRequest,
    JobDescriptionResponse,
)


class JobDescriptionService:
    """Business logic for job description ingestion."""

    def __init__(self):
        self.settings = get_settings()

    def process_job_description(
        self,
        request: JobDescriptionRequest,
    ) -> JobDescriptionResponse:

        raw_text = request.text

        # Reject empty or whitespace-only input
        if not raw_text or not raw_text.strip():
            raise ValueError("Job description cannot be empty")

        # Enforce configurable character limit
        if len(raw_text) > self.settings.max_jd_length:
            raise ValueError(
                f"Job description exceeds the "
                f"{self.settings.max_jd_length} character limit"
            )

        # Normalize line endings
        cleaned_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove trailing spaces from each line
        lines = [line.strip() for line in cleaned_text.split("\n")]

        # Preserve paragraph boundaries, remove excessive blank lines
        cleaned_text = "\n".join(lines)
        cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
        cleaned_text = cleaned_text.strip()

        if len(cleaned_text) < 50:
            raise ValueError(
                "Job description must contain at least 50 characters"
            )

        word_count = len(cleaned_text.split())

        return JobDescriptionResponse(
            character_count=len(cleaned_text),
            word_count=word_count,
            cleaned_text=cleaned_text,
            status="processed",
        )
