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


class IndexedDocument(BaseModel):
    document_id: str
    filename: str
    created_at: str


class SearchResult(BaseModel):
    score: float
    chunk: EmbeddedChunk


class SearchResponse(BaseModel):
    results: list[SearchResult]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    limit: int = Field(5, ge=1, le=20)
    rerank: bool = True
    document_id: str | None = None
    sandbox: bool = False
    llm_provider: str = "gemini"
    llm_model: str | None = None
    llm_api_key: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SearchResult]


class Conversation(BaseModel):
    question: str
    answer: str
    created_at: str
