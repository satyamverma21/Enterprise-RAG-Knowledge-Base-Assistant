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


def chunk(name: str, data: bytes, **params):
    return client.post(
        "/documents/chunk",
        files={"file": (name, data, "application/octet-stream")},
        data=params,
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
    assert "Chunk document" in response.text
    assert 'role="tab"' in response.text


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


def test_chunks_keep_source_metadata_and_pages():
    response = chunk(
        "report.pdf", make_pdf("first page text", "second page text"), chunk_size=1000, overlap=100
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["chunk_size"] == 1000
    assert body["chunk_count"] == 2
    assert [c["page_number"] for c in body["chunks"]] == [1, 2]
    assert [c["chunk_index"] for c in body["chunks"]] == [0, 1]
    assert all(c["document_id"] == body["document_id"] for c in body["chunks"])
    assert "first page" in body["chunks"][0]["text"]
    assert "second page" in body["chunks"][1]["text"]


def test_overlapping_chunks_share_boundary_text():
    text = "abcdefghij" * 12  # 120 chars, no spaces so cuts are exact
    response = chunk("notes.docx", make_docx(text), chunk_size=50, overlap=10)

    assert response.status_code == 200
    chunks = response.json()["chunks"]
    assert [c["char_count"] for c in chunks] == [50, 50, 40]
    assert chunks[0]["text"][-10:] == chunks[1]["text"][:10]
    assert chunks[1]["text"][-10:] == chunks[2]["text"][:10]


def test_chunks_do_not_exceed_chunk_size():
    text = " ".join(f"word{i}" for i in range(200))
    response = chunk("notes.docx", make_docx(text), chunk_size=100, overlap=20)

    assert response.status_code == 200
    chunks = response.json()["chunks"]
    assert len(chunks) > 1
    assert all(c["char_count"] <= 100 for c in chunks)


def test_rejects_overlap_not_smaller_than_chunk_size():
    response = chunk("notes.docx", make_docx("hello"), chunk_size=100, overlap=100)

    assert response.status_code == 400


def test_rejects_invalid_chunk_size():
    response = chunk("notes.docx", make_docx("hello"), chunk_size=0, overlap=0)

    assert response.status_code == 400

