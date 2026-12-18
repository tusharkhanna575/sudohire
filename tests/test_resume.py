"""Tests for POST /api/v1/resumes/extract.

Every PDF is generated in memory with PyMuPDF, so no binary fixtures live in the repo
and no real resume is ever used.
"""

import logging

import pymupdf
import pytest
from fastapi.testclient import TestClient

from core.config import get_settings
from main import app

client = TestClient(app)

URL = "/api/v1/resumes/extract"

RESUME_TEXT = (
    "Jane Doe - Python Backend Developer\n"
    "Skills: Python, FastAPI, AWS Lambda, PostgreSQL\n"
    "Experience: Built REST APIs serving production traffic."
)


def make_pdf(pages: list[str], encrypt: bool = False) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    options = {}
    if encrypt:
        options = {
            "encryption": pymupdf.PDF_ENCRYPT_AES_256,
            "owner_pw": "owner",
            "user_pw": "user",
        }
    data = doc.tobytes(**options)
    doc.close()
    return data


def make_image_only_pdf() -> bytes:
    """A page carrying only a picture, like a scanned resume."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
    pixmap.set_rect(pixmap.irect, (40, 40, 40))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(72, 72, 472, 272), pixmap=pixmap)
    data = doc.tobytes()
    doc.close()
    return data


def upload(content: bytes, filename: str = "resume.pdf", content_type: str = "application/pdf"):
    return client.post(URL, files={"file": (filename, content, content_type)})


def test_extract_valid_pdf():
    response = upload(make_pdf([RESUME_TEXT]))

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["status"] == "extracted"
    assert data["filename"] == "resume.pdf"
    assert data["page_count"] == 1
    assert "FastAPI" in data["extracted_text"]
    assert data["character_count"] == len(data["extracted_text"])


def test_extract_strips_path_from_filename():
    response = upload(make_pdf([RESUME_TEXT]), filename="../../etc/resume.pdf")

    assert response.status_code == 200
    assert response.json()["filename"] == "resume.pdf"


def test_empty_file_rejected():
    response = upload(b"")

    assert response.status_code == 400
    assert response.json()["success"] is False


def test_corrupted_pdf_rejected():
    corrupted = b"%PDF-1.7\n" + b"\x00\xff garbage that is not a pdf body" * 20

    response = upload(corrupted)

    assert response.status_code == 400
    assert response.json()["message"] == "Unable to read the PDF document"


def test_truncated_pdf_rejected():
    valid = make_pdf([RESUME_TEXT])

    response = upload(valid[: len(valid) // 3])

    assert response.status_code == 400


def test_non_pdf_bytes_with_pdf_name_rejected():
    response = upload(b"PK\x03\x04 this is a zip, not a pdf")

    assert response.status_code == 400
    assert response.json()["message"] == "Invalid PDF file"


def test_image_only_pdf_rejected():
    response = upload(make_image_only_pdf())

    assert response.status_code == 400
    assert "scanned or image-based" in response.json()["message"]


def test_blank_page_pdf_rejected():
    response = upload(make_pdf([""]))

    assert response.status_code == 400
    assert "scanned or image-based" in response.json()["message"]


def test_encrypted_pdf_rejected():
    response = upload(make_pdf([RESUME_TEXT], encrypt=True))

    assert response.status_code == 400
    assert "Password-protected" in response.json()["message"]


def test_wrong_content_type_rejected():
    response = upload(make_pdf([RESUME_TEXT]), content_type="text/plain")

    assert response.status_code == 415


def test_wrong_extension_rejected():
    response = upload(make_pdf([RESUME_TEXT]), filename="resume.docx")

    assert response.status_code == 400


def test_oversized_file_rejected():
    max_bytes = get_settings().max_resume_size_mb * 1024 * 1024
    oversized = b"%PDF-1.7\n" + b"0" * max_bytes

    response = upload(oversized)

    assert response.status_code == 413


def test_too_many_pages_rejected():
    max_pages = get_settings().max_resume_pages

    response = upload(make_pdf([RESUME_TEXT] * (max_pages + 1)))

    assert response.status_code == 400
    assert "page limit" in response.json()["message"]


def test_missing_file_rejected():
    response = client.post(URL)

    assert response.status_code == 422


@pytest.mark.parametrize("pdf_factory", [lambda: make_pdf([RESUME_TEXT]), make_image_only_pdf])
def test_logs_never_contain_filename_or_content(caplog, pdf_factory):
    secret_name = "jane-doe-private-resume.pdf"

    with caplog.at_level(logging.DEBUG):
        upload(pdf_factory(), filename=secret_name)

    assert secret_name not in caplog.text
    assert "Jane Doe" not in caplog.text
