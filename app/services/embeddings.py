"""Turn chunk text into normalized sentence-transformer vectors."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.schemas import ChunkedDocument, EmbeddedChunk, EmbeddedDocument

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Raised when a model cannot be loaded or encoding fails."""


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str], model_name: str = DEFAULT_MODEL, batch_size: int = 32
) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not texts:
        return []

    try:
        model = _load_model(model_name)
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    except Exception as exc:
        raise EmbeddingError(f"Embedding with '{model_name}' failed: {exc}") from exc

    # float32 -> plain Python floats so the vectors serialize cleanly.
    return np.asarray(vectors, dtype=np.float32).tolist()


def embed_chunks(
    document: ChunkedDocument,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> EmbeddedDocument:
    vectors = embed_texts([chunk.text for chunk in document.chunks], model_name, batch_size)
    dimension = len(vectors[0]) if vectors else 0

    chunks = [
        EmbeddedChunk(**chunk.model_dump(), embedding=vector)
        for chunk, vector in zip(document.chunks, vectors)
    ]
    return EmbeddedDocument(
        document_id=document.document_id,
        filename=document.filename,
        file_type=document.file_type,
        page_count=document.page_count,
        chunk_size=document.chunk_size,
        overlap=document.overlap,
        chunk_count=len(chunks),
        model=model_name,
        dimension=dimension,
        normalized=True,
        chunks=chunks,
    )
