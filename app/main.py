from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.documents import router as documents_router

INDEX_HTML = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Enterprise RAG Knowledge Base Assistant")
app.include_router(documents_router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
