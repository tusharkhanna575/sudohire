import pymupdf


class PDFParser:
    """Extract text and metadata from PDF documents."""

    def extract_text(self, file_bytes: bytes) -> tuple[str, int]:
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
                if document.is_encrypted:
                    raise ValueError("Password-protected PDFs are not supported")

                page_count = len(document)

                if page_count == 0:
                    raise ValueError("PDF contains no pages")

                extracted_pages = [
                    page.get_text("text").strip()
                    for page in document
                ]

                extracted_text = "\n\n".join(
                    text for text in extracted_pages if text
                )

                if len(extracted_text.strip()) < 30:
                    raise ValueError(
                        "No meaningful text found. "
                        "The PDF may be scanned or image-based."
                    )

                return extracted_text, page_count

        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Unable to read the PDF document") from exc
