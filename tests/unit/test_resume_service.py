"""ResumeService validation, with the PDF parser stubbed where parsing is not the point."""

import pytest
from pdfs import SAMPLE_RESUME_TEXT, build_pdf

from core.config import get_settings
from services.resume_service import ResumeService


class StubParser:
    def __init__(self, text: str = SAMPLE_RESUME_TEXT, pages: int = 1):
        self.text, self.pages, self.calls = text, pages, 0

    def extract_text(self, file_bytes: bytes) -> tuple[str, int]:
        self.calls += 1
        return self.text, self.pages


def process(service, data=b"%PDF-1.7 stub", filename="resume.pdf", content_type="application/pdf"):
    return service.process_resume(filename, content_type, data)


def test_real_pdf_end_to_end():
    result = process(ResumeService(), build_pdf([SAMPLE_RESUME_TEXT]))

    assert result.status == "extracted"
    assert result.page_count == 1
    assert result.character_count == len(result.extracted_text)


def test_filename_path_is_dropped():
    result = process(ResumeService(StubParser()), filename="../../etc/My CV.PDF")

    assert result.filename == "My CV.PDF"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"filename": "resume.docx"}, "Only PDF files"),
        ({"filename": "resume"}, "Only PDF files"),
        ({"content_type": "application/octet-stream"}, "Invalid file type"),
        ({"data": b""}, "Invalid PDF file"),
        ({"data": b"GIF89a not a pdf"}, "Invalid PDF file"),
    ],
)
def test_rejected_before_parsing(kwargs, message):
    parser = StubParser()

    with pytest.raises(ValueError, match=message):
        process(ResumeService(parser), **kwargs)

    assert parser.calls == 0


def test_size_limit_is_inclusive():
    limit = get_settings().max_resume_size_mb * 1024 * 1024
    service = ResumeService(StubParser())
    at_limit = b"%PDF-" + b"0" * (limit - 5)

    assert process(service, at_limit).status == "extracted"
    with pytest.raises(ValueError, match="MB limit"):
        process(service, at_limit + b"0")


def test_page_limit():
    max_pages = get_settings().max_resume_pages

    assert process(ResumeService(StubParser(pages=max_pages))).page_count == max_pages
    with pytest.raises(ValueError, match="page limit"):
        process(ResumeService(StubParser(pages=max_pages + 1)))


def test_parser_errors_propagate_unchanged():
    class FailingParser:
        def extract_text(self, file_bytes):
            raise ValueError("Unable to read the PDF document")

    with pytest.raises(ValueError, match="^Unable to read the PDF document$"):
        process(ResumeService(FailingParser()))
