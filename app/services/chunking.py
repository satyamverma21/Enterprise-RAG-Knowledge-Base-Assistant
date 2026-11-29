"""Split extracted pages into fixed-size, overlapping chunks with source metadata."""

from app.schemas import Chunk, ChunkedDocument, ExtractedDocument


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a word or line boundary, but never give up more than half the window.
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut - start >= max(size // 2, overlap + 1):
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(
    document: ExtractedDocument, chunk_size: int, overlap: int
) -> ChunkedDocument:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    # Chunks never cross pages, so every chunk has exactly one page_number.
    chunks: list[Chunk] = []
    for page in document.pages:
        for text in _chunk_text(page.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    document_id=document.document_id,
                    filename=document.filename,
                    file_type=document.file_type,
                    page_number=page.page_number,
                    text=text,
                    char_count=len(text),
                )
            )

    return ChunkedDocument(
        document_id=document.document_id,
        filename=document.filename,
        file_type=document.file_type,
        page_count=document.page_count,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_count=len(chunks),
        chunks=chunks,
    )
