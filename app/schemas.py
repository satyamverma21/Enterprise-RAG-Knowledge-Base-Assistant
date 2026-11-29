from pydantic import BaseModel, Field


class Page(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str


class ExtractedDocument(BaseModel):
    document_id: str
    filename: str
    file_type: str
    page_count: int
    char_count: int
    pages: list[Page]


class Chunk(BaseModel):
    chunk_index: int = Field(..., ge=0)
    document_id: str
    filename: str
    file_type: str
    page_number: int = Field(..., ge=1)
    text: str
    char_count: int


class ChunkedDocument(BaseModel):
    document_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_size: int
    overlap: int
    chunk_count: int
    chunks: list[Chunk]


class EmbeddedChunk(Chunk):
    embedding: list[float]


class EmbeddedDocument(BaseModel):
    document_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_size: int
    overlap: int
    chunk_count: int
    model: str
    dimension: int
    normalized: bool
    chunks: list[EmbeddedChunk]
