import json
import urllib.error
import urllib.request
from uuid import uuid5, NAMESPACE_URL

from app.config import QDRANT_COLLECTION, QDRANT_URL
from app.schemas import EmbeddedChunk


def _request(method: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(f"{QDRANT_URL}{path}", method=method, headers={"Content-Type": "application/json"})
    if body is not None:
        request.data = json.dumps(body).encode()
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if method == "PUT" and path.startswith("/collections/") and exc.code == 409:
            return {}
        raise RuntimeError(f"Qdrant request failed ({exc.code})") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Qdrant unavailable at {QDRANT_URL}") from exc


def ensure_collection(dimension: int) -> None:
    try:
        _request("PUT", f"/collections/{QDRANT_COLLECTION}", {"vectors": {"size": dimension, "distance": "Cosine"}})
    except RuntimeError:
        raise


def upsert(chunks: list[EmbeddedChunk]) -> None:
    if not chunks:
        return
    ensure_collection(len(chunks[0].embedding))
    points = [{"id": str(uuid5(NAMESPACE_URL, f"{chunk.document_id}:{chunk.chunk_index}")), "vector": chunk.embedding, "payload": chunk.model_dump()} for chunk in chunks]
    _request("PUT", f"/collections/{QDRANT_COLLECTION}/points", {"points": points})


def search(vector: list[float], limit: int, document_id: str | None = None) -> list[tuple[float, EmbeddedChunk]]:
    filters = {"must": [{"key": "document_id", "match": {"value": document_id}}]} if document_id else None
    response = _request("POST", f"/collections/{QDRANT_COLLECTION}/points/search", {"vector": vector, "limit": limit, "with_payload": True, **({"filter": filters} if filters else {})})
    return [(item["score"], EmbeddedChunk.model_validate(item["payload"])) for item in response.get("result", [])]


def scroll(limit: int = 10000, document_id: str | None = None) -> list[EmbeddedChunk]:
    filters = {"must": [{"key": "document_id", "match": {"value": document_id}}]} if document_id else None
    body = {"limit": limit, "with_payload": True, **({"filter": filters} if filters else {})}
    response = _request("POST", f"/collections/{QDRANT_COLLECTION}/points/scroll", body)
    return [EmbeddedChunk.model_validate(item["payload"]) for item in response.get("result", {}).get("points", [])]


def delete(document_id: str) -> None:
    _request("POST", f"/collections/{QDRANT_COLLECTION}/points/delete", {"filter": {"must": [{"key": "document_id", "match": {"value": document_id}}]}})
