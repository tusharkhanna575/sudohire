"""PDFParser on its own, without the HTTP layer or ResumeService checks."""

import pymupdf
import pytest
from pdfs import (
    SAMPLE_RESUME_TEXT,
    build_pdf,
    corrupted_pdf,
    image_only_pdf,
    truncated_pdf,
)

from parsers.pdf_parser import PDFParser


@pytest.fixture
def parser():
    return PDFParser()


def test_extracts_text_and_page_count(parser):
    text, pages = parser.extract_text(build_pdf([SAMPLE_RESUME_TEXT]))

    assert pages == 1
    assert "Python Backend Developer" in text
    assert "FastAPI" in text


def test_joins_pages_and_skips_blank_ones(parser):
    data = build_pdf(["First page: Python and FastAPI", "", "Third page: AWS Lambda and SAM"])

    text, pages = parser.extract_text(data)

    assert pages == 3
    assert text == "First page: Python and FastAPI\n\nThird page: AWS Lambda and SAM"


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"%PDF-", id="header-only"),
        pytest.param(corrupted_pdf(), id="corrupted"),
        pytest.param(truncated_pdf(), id="truncated"),
        pytest.param(b"PK\x03\x04 a zip file, not a PDF", id="not-a-pdf"),
    ],
)
def test_unreadable_documents_raise_a_safe_error(parser, data):
    with pytest.raises(ValueError) as caught:
        parser.extract_text(data)

    message = str(caught.value)
    assert message in {
        "Unable to read the PDF document",
        "PDF contains no pages",
        "No meaningful text found. The PDF may be scanned or image-based.",
    }


def test_library_error_text_is_not_exposed(parser):
    with pytest.raises(ValueError, match="^Unable to read the PDF document$") as caught:
        parser.extract_text(b"not a pdf at all")

    # The original PyMuPDF error is chained for debugging, not shown to users.
    assert caught.value.__cause__ is not None


def test_encrypted_pdf_rejected(parser):
    with pytest.raises(ValueError, match="Password-protected"):
        parser.extract_text(build_pdf([SAMPLE_RESUME_TEXT], encrypt=True))


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(image_only_pdf(), id="image-only"),
        pytest.param(build_pdf([""]), id="blank-page"),
        pytest.param(build_pdf(["Too short"]), id="under-threshold"),
    ],
)
def test_documents_without_meaningful_text_rejected(parser, data):
    with pytest.raises(ValueError, match="scanned or image-based"):
        parser.extract_text(data)


def test_text_at_threshold_is_accepted(parser):
    text, _ = parser.extract_text(build_pdf(["x" * 30]))

    assert text == "x" * 30


def test_zero_page_document_rejected(parser, monkeypatch):
    # PyMuPDF refuses to save a PDF with no pages, so fake the opened document.
    class EmptyDocument:
        is_encrypted = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __len__(self):
            return 0

    monkeypatch.setattr(pymupdf, "open", lambda **kwargs: EmptyDocument())

    with pytest.raises(ValueError, match="no pages"):
        parser.extract_text(b"%PDF-1.7")
