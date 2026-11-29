# Enterprise RAG Knowledge Base Assistant

FastAPI service and visual browser UI for turning PDF and DOCX files into searchable knowledge, then answering questions with grounded evidence.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Run

Copy `.env.example` to `.env`, set `GEMINI_API_KEY`, then run the command above. The application loads `.env` automatically; `--env-file .env` is also supported.

Open <http://127.0.0.1:8000/> for the single-page UI. API documentation is available at <http://127.0.0.1:8000/docs>.

## UI workflow

The UI is organized into four areas:

- **Documents**: upload files, view indexed documents, and remove all indexed data.
- **Sandbox**: run extraction, chunking, embedding, indexing, search, evidence, and answer generation as separate visible stages. Each stage processes the output of the previous stage and displays its result.
- **Chat history**: review previous questions and answers, or clear the conversation history.
- **Settings**: configure chunking, retrieval, embedding, and answer-generation options. Settings is the final tab; the settings icon is also available in the top-right area.

The embedding model is loaded once and reused by the process. The first embedding request may download it, so the initial request can take longer. Configure the answer model under **Settings**:

- Provider: currently Google Gemini
- LLM model: for example `gemini-2.0-flash`
- API key: masked by default, with a show/hide control

The optional browser key is sent only with the answer request and is stored in that browser's local storage. For shared or production deployments, prefer `GEMINI_API_KEY` in the server environment instead.

## API

All document endpoints accept a multipart `file` upload. Supported formats are `.pdf` and `.docx`; uploads are limited to 20 MB.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health check |
| `POST /documents/extract` | Extract page-level text and metadata |
| `POST /documents/chunk` | Extract and split text into chunks |
| `POST /documents/embed` | Extract, chunk, and generate embeddings |
| `POST /documents/index` | Extract, chunk, embed, and add a document to Qdrant |
| `GET /documents/search?query=...` | Search indexed chunks by cosine similarity |
| `DELETE /documents/{document_id}` | Remove an indexed document |
| `DELETE /documents` | Remove all indexed documents and vectors |
| `POST /chat` | Retrieve indexed evidence and generate a grounded Gemini answer |
| `GET /chat/history` | List saved chat questions and answers |
| `DELETE /chat/history` | Clear saved chat history |

Chunk and embedding endpoints accept these form fields:

- `chunk_size`: maximum chunk length, default `1000`
- `overlap`: shared boundary length, default `200`
- `model`: Sentence Transformers model for `/embed`
- `batch_size`: embedding batch size, default `32`

The default embedding model is defined in `app/services/embeddings.py`. The first embedding request may download the model; subsequent requests reuse the loaded model.

`POST /chat` accepts `question`, `limit`, and optional answer settings:

- `llm_provider`: currently `gemini`
- `llm_model`: Gemini model name; falls back to `GEMINI_MODEL`
- `llm_api_key`: optional per-request key; falls back to `GEMINI_API_KEY`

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

Qdrant is used for persistent vector storage and PostgreSQL is supported for application metadata. Without `DATABASE_URL`, the app uses the local SQLite database at `data/app.db`. Add `GEMINI_API_KEY` from Google AI Studio for chat. `GEMINI_MODEL` may be set to choose the server-side default model.

Retrieval combines dense cosine search, BM25 lexical search, and an optional MS MARCO cross-encoder reranker. The API falls back to hybrid scores if the reranker model cannot be downloaded.
