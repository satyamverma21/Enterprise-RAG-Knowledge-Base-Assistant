from fastapi import FastAPI

from app.api.documents import router as documents_router

app = FastAPI(title="Enterprise RAG Knowledge Base Assistant")
app.include_router(documents_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
