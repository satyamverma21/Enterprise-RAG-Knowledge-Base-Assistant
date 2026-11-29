# Enterprise RAG Knowledge Base Assistant

FastAPI service for turning PDF and DOCX files into structured text, overlapping chunks, and normalized sentence embeddings.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Run

```bash
uv run uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/> for the upload UI. API documentation is available at <http://127.0.0.1:8000/docs>.

## API

All document endpoints accept a multipart `file` upload. Supported formats are `.pdf` and `.docx`; uploads are limited to 20 MB.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health check |
| `POST /documents/extract` | Extract page-level text and metadata |
| `POST /documents/chunk` | Extract and split text into chunks |
| `POST /documents/embed` | Extract, chunk, and generate embeddings |

Chunk and embedding endpoints accept these form fields:

- `chunk_size`: maximum chunk length, default `1000`
- `overlap`: shared boundary length, default `200`
- `model`: Sentence Transformers model for `/embed`
- `batch_size`: embedding batch size, default `32`

The default embedding model is defined in `app/services/embeddings.py`. The first embedding request may download the model.

## Tests

```bash
uv run pytest
```

Embedding tests replace the model with a deterministic stand-in, so the test suite does not download a real model.

## Project layout

```text
app/
├── api/              HTTP routes
├── services/         extraction, chunking, and embeddings
├── static/            browser upload UI
├── main.py            FastAPI application
└── schemas.py        response models
tests/                API and processing tests
```

Vector storage, retrieval, and question answering are planned in `roadmap.md` but are not implemented yet.
