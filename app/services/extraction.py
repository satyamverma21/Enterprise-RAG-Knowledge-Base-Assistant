"""Extract structured, page-aware text from PDF and DOCX files."""

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pymupdf
from docx import Document

from app.schemas import ExtractedDocument, Page


class ExtractionError(Exception):
    """The file could not be parsed or contains no usable text."""


def _extract_pdf(data: bytes) -> list[Page]:
    # PyMuPDF needs the bytes kept alive while the document is open.
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        return [
            Page(page_number=index + 1, text=page.get_text("text"))
            for index, page in enumerate(pdf)
        ]


def _extract_docx(data: bytes) -> list[Page]:
    # DOCX has no fixed pages, so all content belongs to page 1.
    document = Document(BytesIO(data))
    lines: list[str] = []
    for block in document.iter_inner_content():
        if hasattr(block, "rows"):  # table
            for row in block.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        elif block.text.strip():
            lines.append(block.text)
    return [Page(page_number=1, text="\n".join(lines))]


_EXTRACTORS = {".pdf": ("pdf", _extract_pdf), ".docx": ("docx", _extract_docx)}


def extract_document(filename: str, data: bytes) -> ExtractedDocument:
    extension = Path(filename).suffix.lower()
    if extension not in _EXTRACTORS:
        raise ExtractionError(f"Unsupported file type: {extension or 'none'}")

    file_type, extractor = _EXTRACTORS[extension]
    try:
        pages = extractor(data)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read {file_type.upper()} file: {exc}") from exc

    char_count = sum(len(page.text.strip()) for page in pages)
    if char_count == 0:
        raise ExtractionError("Document contains no extractable text")

    return ExtractedDocument(
        document_id=uuid4().hex,
        filename=filename,
        file_type=file_type,
        page_count=len(pages),
        char_count=char_count,
        pages=pages,
    )
