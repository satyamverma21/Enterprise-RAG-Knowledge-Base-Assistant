from app.schemas import EmbeddedChunk
from app.services.retrieval import bm25_score, hybrid


def chunk(index: int, text: str) -> EmbeddedChunk:
    return EmbeddedChunk(chunk_id=f"c{index}", document_id="d", filename="x.pdf", file_type="pdf", chunk_index=index, page_number=1, text=text, char_count=len(text), embedding=[1.0])


def test_bm25_prefers_matching_terms():
    assert bm25_score("retention policy", "retention policy is seven years", ["retention policy is seven years", "travel expenses"])


def test_hybrid_merges_dense_and_lexical_candidates():
    lexical = [chunk(1, "travel expenses policy")]
    result = hybrid("travel expenses", [(0.1, chunk(0, "unrelated"))], lexical, 2)
    assert {item.chunk_index for _, item in result} == {0, 1}
