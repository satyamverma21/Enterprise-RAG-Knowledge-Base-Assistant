from io import BytesIO

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def make_pdf(*pages: str) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def make_docx(*paragraphs: str) -> bytes:
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def upload(name: str, data: bytes):
    return client.post(
        "/documents/extract", files={"file": (name, data, "application/octet-stream")}
    )


def test_pdf_preserves_pages_and_metadata():
    response = upload("report.pdf", make_pdf("first page", "second page"))

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["file_type"] == "pdf"
    assert body["page_count"] == 2
    assert [page["page_number"] for page in body["pages"]] == [1, 2]
    assert "first page" in body["pages"][0]["text"]
    assert "second page" in body["pages"][1]["text"]
    assert body["document_id"]


def test_docx_extracts_text():
    response = upload("notes.docx", make_docx("Hello docx", "Second paragraph"))

    assert response.status_code == 200
    body = response.json()
    assert body["file_type"] == "docx"
    assert body["page_count"] == 1
    assert "Hello docx" in body["pages"][0]["text"]
    assert "Second paragraph" in body["pages"][0]["text"]


def test_serves_upload_ui():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Document Ingestion" in response.text


def test_rejects_unsupported_type():
    assert upload("data.txt", b"hello").status_code == 400


def test_rejects_empty_upload():
    assert upload("empty.pdf", b"").status_code == 400


def test_rejects_corrupt_pdf():
    assert upload("broken.pdf", b"not a pdf").status_code == 422


def test_rejects_pdf_without_text():
    pdf = pymupdf.open()
    pdf.new_page()
    data = pdf.tobytes()
    pdf.close()
    assert upload("scan.pdf", data).status_code == 422
