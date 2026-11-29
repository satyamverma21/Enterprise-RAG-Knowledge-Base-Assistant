from io import BytesIO

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from app.main import app
from app.services.embeddings import EmbeddingError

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


def embed(name: str, data: bytes, **params):
    return client.post(
        "/documents/embed",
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
    assert "Knowledge Base" in response.text
    assert "Indexed documents" in response.text
    assert "Pipeline sandbox" in response.text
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


def fake_embed_texts(texts, model_name, batch_size):
    # Deterministic stand-in so tests never download a real model.
    return [[len(text), 0.5, -0.25, 1.0] for text in texts]


def test_embeds_every_chunk_with_metadata(monkeypatch):
    monkeypatch.setattr("app.services.embeddings.embed_texts", fake_embed_texts)

    response = embed(
        "report.pdf",
        make_pdf("first page text", "second page text"),
        chunk_size=1000,
        overlap=100,
        model="test/model",
        batch_size=8,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "test/model"
    assert body["dimension"] == 4
    assert body["normalized"] is True
    assert body["chunk_count"] == 2
    assert len(body["chunks"]) == 2
    assert [c["page_number"] for c in body["chunks"]] == [1, 2]
    assert all(len(c["embedding"]) == 4 for c in body["chunks"])
    assert body["chunks"][0]["embedding"][0] == len(body["chunks"][0]["text"])


def test_embed_rejects_bad_chunk_settings():
    response = embed("notes.docx", make_docx("hello"), chunk_size=50, overlap=50)

    assert response.status_code == 400


def test_embed_rejects_invalid_batch_size():
    response = embed("notes.docx", make_docx("hello"), batch_size=0)

    assert response.status_code == 400


def test_embed_reports_model_failure(monkeypatch):
    def broken(texts, model_name, batch_size):
        raise EmbeddingError("model unavailable")

    monkeypatch.setattr("app.services.embeddings.embed_texts", broken)

    response = embed("notes.docx", make_docx("hello"), model="missing/model")

    assert response.status_code == 422
    assert "model unavailable" in response.json()["detail"]

