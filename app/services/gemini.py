import json
import urllib.error
import urllib.request

from app.config import GEMINI_API_KEY, GEMINI_MODEL


def answer(question: str, sources: list[dict], model: str | None = None, api_key: str | None = None) -> str:
    api_key = api_key or GEMINI_API_KEY
    model = model or GEMINI_MODEL
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    context = "\n\n".join(f"[{i + 1}] {source['text']} (page {source['page_number']}, {source['filename']})" for i, source in enumerate(sources))
    prompt = f"Answer using only the sources below. If they do not contain the answer, say so. Cite sources like [1].\n\nSources:\n{context}\n\nQuestion: {question}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    request = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini request failed ({exc.code}): {detail[:500]}") from exc
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc
