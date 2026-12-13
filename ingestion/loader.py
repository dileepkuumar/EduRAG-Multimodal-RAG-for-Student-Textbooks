"""
Upload validation: file type, size, page count, safe filenames and file hash.

The file hash doubles as the book ID, so uploading the same PDF twice is
detected before any processing (spec: "use a file hash to prevent duplicate
indexing").
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

PDF_MAGIC = b"%PDF-"
BOOK_ID_LENGTH = 16
BOOK_ID_RE = re.compile(rf"^[0-9a-f]{{{BOOK_ID_LENGTH}}}$")


class UploadError(ValueError):
    """Raised when an upload is rejected. The message is safe to show users."""


@dataclass
class ValidatedPDF:
    book_id: str
    file_hash: str
    filename: str
    page_count: int


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def book_id_from_hash(file_hash: str) -> str:
    return file_hash[:BOOK_ID_LENGTH]


def is_valid_book_id(book_id: str) -> bool:
    return bool(BOOK_ID_RE.match(book_id or ""))


def sanitize_filename(name: str) -> str:
    """Keep only the base name and a safe character set (no path traversal)."""
    base = Path(name or "book.pdf").name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .") or "book.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:120]


def validate_pdf_bytes(
    data: bytes, filename: str, max_mb: int, max_pages: int
) -> ValidatedPDF:
    """Check that the upload really is a readable PDF within our limits."""
    if not data:
        raise UploadError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise UploadError(f"File is larger than the {max_mb} MB limit.")
    if not data.startswith(PDF_MAGIC):
        # We check magic bytes instead of trusting the extension/MIME type.
        raise UploadError("Only PDF files are supported (file is not a PDF).")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UploadError("Password-protected PDFs are not supported.")
            page_count = len(doc)
    except UploadError:
        raise
    except Exception as exc:  # PyMuPDF raises various errors for broken files
        raise UploadError("The PDF could not be opened (file may be corrupted).") from exc
    if page_count == 0:
        raise UploadError("The PDF has no pages.")
    if page_count > max_pages:
        raise UploadError(f"The PDF has {page_count} pages; the limit is {max_pages}.")

    file_hash = file_sha256(data)
    return ValidatedPDF(
        book_id=book_id_from_hash(file_hash),
        file_hash=file_hash,
        filename=sanitize_filename(filename),
        page_count=page_count,
    )
