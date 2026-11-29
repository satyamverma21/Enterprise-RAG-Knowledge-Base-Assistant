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
