from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.documents import router as documents_router
from app.api.chat import router as chat_router

app = FastAPI(title="Enterprise RAG Knowledge Base Assistant")
app.include_router(documents_router)
app.include_router(chat_router)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
