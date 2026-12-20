"""In-memory PDF builders shared by unit, integration and contract tests.

Every document is generated with PyMuPDF at test time, so no binary fixtures
live in the repository and no real resume is ever used.
"""

import pymupdf

# Enough text to clear the parser's "meaningful text" threshold.
SAMPLE_RESUME_TEXT = (
    "Jane Doe - Python Backend Developer\n"
    "Skills: Python, FastAPI, AWS Lambda, PostgreSQL\n"
    "Experience: Built REST APIs serving production traffic."
)


def build_pdf(pages: list[str], *, encrypt: bool = False, fontsize: float = 11) -> bytes:
    """A PDF with one page per entry; an empty string makes a blank page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=fontsize)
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


def image_only_pdf() -> bytes:
    """A page carrying only a picture, like a scanned resume."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
    pixmap.set_rect(pixmap.irect, (40, 40, 40))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(72, 72, 472, 272), pixmap=pixmap)
    data = doc.tobytes()
    doc.close()
    return data


def corrupted_pdf() -> bytes:
    """Starts with a valid PDF header, then garbage."""
    return b"%PDF-1.7\n" + b"\x00\xff garbage that is not a PDF body " * 20


def truncated_pdf() -> bytes:
    """A real PDF cut off halfway, as from an interrupted upload."""
    data = build_pdf([SAMPLE_RESUME_TEXT])
    return data[: len(data) // 2]
