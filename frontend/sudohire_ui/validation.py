"""Client-side checks before anything is sent to the API.

These save the user a round trip and keep obviously wrong files off the
network. The API checks everything again; these are not a security boundary.
Messages never quote the file name or its content.
"""

from __future__ import annotations

import re

PDF_MAGIC = b"%PDF-"
PDF_MIME_TYPES = {"application/pdf", "application/x-pdf"}
MIN_JD_CHARS = 50  # Same floor as the API's job description parser.

# Same rules as providers.credentials.VertexCredentials.
_PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_LOCATION = re.compile(r"^[a-z]+(?:-[a-z0-9]+)+$|^global$")


def validate_resume(
    filename: str | None, content_type: str | None, data: bytes, max_bytes: int
) -> list[str]:
    """Problems with an uploaded resume; an empty list means it can be sent."""
    errors: list[str] = []
    if not filename or not filename.lower().endswith(".pdf"):
        errors.append("The resume must be a .pdf file.")
    if content_type and content_type.lower() not in PDF_MIME_TYPES:
        errors.append("The resume must be a PDF (the file type is not application/pdf).")
    if not data:
        errors.append("The resume file is empty.")
    elif len(data) > max_bytes:
        errors.append(f"The resume is larger than {max_bytes // (1024 * 1024)} MB.")
    elif not data.startswith(PDF_MAGIC):
        errors.append("The file does not look like a PDF (it lacks a PDF header).")
    return errors


def validate_job_description(text: str, max_chars: int) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return ["Paste the job description."]
    if len(stripped) < MIN_JD_CHARS:
        return [f"The job description is too short (at least {MIN_JD_CHARS} characters)."]
    if len(text) > max_chars:
        return [f"The job description is longer than {max_chars:,} characters."]
    return []


def validate_vertex_target(project_id: str, location: str) -> list[str]:
    errors: list[str] = []
    if not _PROJECT_ID.match(project_id.strip()):
        errors.append(
            "Enter a valid Google Cloud project ID (6-30 lowercase letters, digits or hyphens)."
        )
    if not _LOCATION.match(location.strip()):
        errors.append("Enter a valid Vertex AI region, for example us-central1.")
    return errors
