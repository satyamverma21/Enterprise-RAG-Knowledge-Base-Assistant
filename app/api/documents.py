from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.schemas import ChunkedDocument, EmbeddedDocument, ExtractedDocument
from app.services.chunking import chunk_document
from app.services.embeddings import DEFAULT_MODEL, EmbeddingError, embed_chunks
from app.services.extraction import ExtractionError, extract_document

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}

router = APIRouter(prefix="/documents", tags=["documents"])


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
