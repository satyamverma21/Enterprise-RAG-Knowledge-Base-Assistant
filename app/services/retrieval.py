"""Hybrid retrieval: dense Qdrant candidates, BM25 lexical candidates, then optional cross-encoder reranking."""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from app.schemas import EmbeddedChunk

TOKEN = re.compile(r"\b\w+\b")


def _id(item: EmbeddedChunk) -> str:
    return f"{item.document_id}:{item.chunk_index}"


def bm25_score(query: str, text: str, documents: list[str]) -> float:
    terms = TOKEN.findall(query.lower())
    tokens = TOKEN.findall(text.lower())
    if not terms or not tokens:
        return 0.0
    avg_len = sum(len(TOKEN.findall(doc)) for doc in documents) / max(len(documents), 1)
    counts = Counter(tokens)
    score = 0.0
    for term in terms:
        if not counts[term]:
            continue
        df = sum(term in TOKEN.findall(doc.lower()) for doc in documents)
        idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
        score += idf * counts[term] * 2.2 / (counts[term] + 1.2 * (0.75 + 0.25 * len(tokens) / max(avg_len, 1)))
    return score


def hybrid(query: str, semantic: list[tuple[float, EmbeddedChunk]], lexical: list[EmbeddedChunk], limit: int) -> list[tuple[float, EmbeddedChunk]]:
    pool = {_id(item): item for _, item in semantic}
    pool.update({_id(item): item for item in lexical})
    values = list(pool.values())
    texts = [item.text for item in values]
    semantic_scores = {_id(item): score for score, item in semantic}
    scored = []
    for item in values:
        dense = semantic_scores.get(_id(item), 0.0)
        lexical_score = bm25_score(query, item.text, texts)
        scored.append((0.65 * dense + 0.35 * lexical_score, item))
    return sorted(scored, key=lambda pair: pair[0], reverse=True)[:limit]


@lru_cache(maxsize=2)
def _load_reranker(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank(query: str, results: list[tuple[float, EmbeddedChunk]], model_name: str | None = None) -> list[tuple[float, EmbeddedChunk]]:
    if not results:
        return []
    try:
        model = _load_reranker(model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2")
        scores = model.predict([(query, item.text) for _, item in results])
        return sorted(zip((float(score) for score in scores), (item for _, item in results)), key=lambda pair: pair[0], reverse=True)
    except Exception:
        # Retrieval remains available when the optional reranker model is offline.
        return results
