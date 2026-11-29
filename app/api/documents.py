from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.schemas import ChunkedDocument, EmbeddedDocument, ExtractedDocument, IndexedDocument, SearchResponse, SearchResult
from app.services.chunking import chunk_document
from app.services.embeddings import DEFAULT_MODEL, EmbeddingError, embed_chunks, embed_texts
from app.services.extraction import ExtractionError, extract_document
from app.services.qdrant import delete as delete_vectors, search, scroll, upsert
from app.services.retrieval import hybrid, rerank
from app.api.dependencies import current_user
from app.services.database import connect

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=list[IndexedDocument])
def list_documents(username: str = Depends(current_user)) -> list[IndexedDocument]:
    with connect() as database:
        rows = database.execute(
            "SELECT document_id, filename, created_at FROM documents WHERE username = ? ORDER BY created_at DESC",
            (username,),
        ).fetchall()
    return [IndexedDocument.model_validate(dict(row)) for row in rows]


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def remove_all_documents(username: str = Depends(current_user)) -> None:
    with connect() as database:
        rows = database.execute("SELECT document_id FROM documents WHERE username = ?", (username,)).fetchall()
    try:
        for row in rows:
            delete_vectors(row["document_id"])
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    with connect() as database:
        database.execute("DELETE FROM documents WHERE username = ?", (username,))
        database.commit()


@router.post("/sandbox/index", response_model=EmbeddedDocument)
async def sandbox_index(document: EmbeddedDocument) -> EmbeddedDocument:
    """Index one sandbox result without persisting it in the document library."""
    try:
        await run_in_threadpool(upsert, document.chunks)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return document


@router.delete("/sandbox/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_sandbox_index(document_id: str) -> None:
    try:
        await run_in_threadpool(delete_vectors, document_id)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.post("/sandbox/chunk", response_model=ChunkedDocument)
def sandbox_chunk(document: ExtractedDocument, chunk_size: int = 1000, overlap: int = 200) -> ChunkedDocument:
    _check_chunk_settings(chunk_size, overlap)
    return chunk_document(document, chunk_size, overlap)


@router.post("/sandbox/embed", response_model=EmbeddedDocument)
async def sandbox_embed(document: ChunkedDocument, model: str = DEFAULT_MODEL, batch_size: int = 32) -> EmbeddedDocument:
    if batch_size < 1:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "batch_size must be at least 1")
    try:
        return await run_in_threadpool(embed_chunks, document, model, batch_size)
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/{document_id}/inspect", response_model=EmbeddedDocument)
async def inspect_document(document_id: str, username: str = Depends(current_user)) -> EmbeddedDocument:
    """Return the stored chunks and vectors used by the sandbox."""
    with connect() as database:
        owned = database.execute(
            "SELECT 1 FROM documents WHERE document_id = ? AND username = ?",
            (document_id, username),
        ).fetchone()
    if not owned:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document is not indexed")
    try:
        chunks = await run_in_threadpool(scroll, 10000, document_id)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    if not chunks:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Indexed document has no chunks")
    first = chunks[0]
    return EmbeddedDocument(
        document_id=first.document_id,
        filename=first.filename,
        file_type=first.file_type,
        page_count=max(chunk.page_number for chunk in chunks),
        chunk_size=max(chunk.char_count for chunk in chunks),
        overlap=0,
        chunk_count=len(chunks),
        model=DEFAULT_MODEL,
        dimension=len(first.embedding),
        normalized=True,
        chunks=chunks,
    )


async def _read_document(file: UploadFile) -> ExtractedDocument:
    filename = file.filename or ""
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Only {', '.join(sorted(ALLOWED_EXTENSIONS))} files are supported",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File exceeds the 20 MB limit"
        )

    try:
        return extract_document(filename, data)
    except ExtractionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


def _check_chunk_settings(chunk_size: int, overlap: int) -> None:
    if chunk_size < 1 or overlap < 0:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "chunk_size must be positive and overlap cannot be negative",
        )
    if overlap >= chunk_size:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "overlap must be smaller than chunk_size"
        )


@router.post(
    "/extract",
    response_model=ExtractedDocument,
    responses={400: {"description": "Invalid file"}, 422: {"description": "Extraction failed"}},
)
async def extract(file: UploadFile = File(...)) -> ExtractedDocument:
    return await _read_document(file)


@router.post(
    "/chunk",
    response_model=ChunkedDocument,
    responses={
        400: {"description": "Invalid file or chunk settings"},
        422: {"description": "Extraction failed"},
    },
)
async def chunk(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    overlap: int = Form(200),
) -> ChunkedDocument:
    _check_chunk_settings(chunk_size, overlap)
    return chunk_document(await _read_document(file), chunk_size, overlap)


@router.post(
    "/embed",
    response_model=EmbeddedDocument,
    responses={
        400: {"description": "Invalid file or chunk settings"},
        422: {"description": "Extraction or embedding failed"},
    },
)
async def embed(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    overlap: int = Form(200),
    model: str = Form(DEFAULT_MODEL),
    batch_size: int = Form(32),
) -> EmbeddedDocument:
    _check_chunk_settings(chunk_size, overlap)
    if batch_size < 1:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "batch_size must be at least 1")

    chunked = chunk_document(await _read_document(file), chunk_size, overlap)
    try:
        # Encoding is CPU-bound, so keep it off the event loop.
        return await run_in_threadpool(embed_chunks, chunked, model, batch_size)
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.post("/index", response_model=EmbeddedDocument)
async def index_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    overlap: int = Form(200),
    model: str = Form(DEFAULT_MODEL),
    batch_size: int = Form(32),
    username: str = Depends(current_user),
) -> EmbeddedDocument:
    result = await embed(file, chunk_size, overlap, model, batch_size)
    try:
        await run_in_threadpool(upsert, result.chunks)
        with connect() as database:
            database.execute("INSERT OR REPLACE INTO documents(document_id, username, filename) VALUES (?, ?, ?)", (result.document_id, username, result.filename))
            database.commit()
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return result


@router.get("/search", response_model=SearchResponse)
async def search_documents(
    query: str,
    limit: int = 5,
    document_id: str | None = None,
    sandbox: bool = False,
    model: str = DEFAULT_MODEL,
    username: str = Depends(current_user),
) -> SearchResponse:
    if not query.strip() or limit < 1 or limit > 100:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "query is required and limit must be between 1 and 100")
    try:
        vector = (await run_in_threadpool(embed_texts, [query], model, 1))[0]
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    try:
        allowed = None
        with connect() as database:
            allowed = {row["document_id"] for row in database.execute("SELECT document_id FROM documents WHERE username = ?", (username,))}
        if document_id and not sandbox and document_id not in allowed:
            matches = []
        else:
            semantic = await run_in_threadpool(search, vector, limit * 10, document_id)
            lexical = await run_in_threadpool(scroll, 10000, document_id)
            matches = hybrid(query, semantic, lexical, limit)
            matches = await run_in_threadpool(rerank, query, matches)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return SearchResponse(results=[SearchResult(score=score, chunk=chunk) for score, chunk in matches])


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(document_id: str, username: str = Depends(current_user)) -> None:
    with connect() as database:
        owned = database.execute("SELECT 1 FROM documents WHERE document_id = ? AND username = ?", (document_id, username)).fetchone()
        if not owned:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document is not indexed")
        database.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        database.commit()
    try:
        delete_vectors(document_id)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
