from pathlib import Path

from core.config import get_settings
from parsers.pdf_parser import PDFParser
from schemas.resume import ResumeExtractionResponse


class ResumeService:
    """Business logic for resume ingestion."""

    def __init__(self, pdf_parser: PDFParser | None = None):
        self.pdf_parser = pdf_parser or PDFParser()
        self.settings = get_settings()

    def process_resume(
        self,
        filename: str,
        content_type: str,
        file_bytes: bytes,
    ) -> ResumeExtractionResponse:

        # Validate extension
        if Path(filename).suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported")

        # Validate MIME type
        if content_type != "application/pdf":
            raise ValueError("Invalid file type. Expected application/pdf")

        # Validate PDF signature
        if not file_bytes.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF file")

        # Validate file size
        max_size = self.settings.max_resume_size_mb * 1024 * 1024

        if len(file_bytes) > max_size:
            raise ValueError(
                f"File exceeds the {self.settings.max_resume_size_mb} MB limit"
            )

        # Extract text
        extracted_text, page_count = self.pdf_parser.extract_text(file_bytes)

        # Validate page count
        if page_count > self.settings.max_resume_pages:
            raise ValueError(
                f"PDF exceeds the {self.settings.max_resume_pages} page limit"
            )

        return ResumeExtractionResponse(
            filename=Path(filename).name,
            page_count=page_count,
            character_count=len(extracted_text),
            extracted_text=extracted_text,
            status="extracted",
        )