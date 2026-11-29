from fastapi import APIRouter, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.schemas import ChatRequest, ChatResponse, Conversation, SearchResult
from app.api.dependencies import current_user
from app.services.embeddings import DEFAULT_MODEL, EmbeddingError, embed_texts
from app.services.gemini import answer
from app.services.qdrant import search, scroll
from app.services.retrieval import hybrid, rerank
from app.services.database import connect

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, username: str = Depends(current_user)) -> ChatResponse:
    try:
        vector = (await run_in_threadpool(embed_texts, [request.question], DEFAULT_MODEL, 1))[0]
        with connect() as database:
            allowed = {row["document_id"] for row in database.execute("SELECT document_id FROM documents WHERE username = ?", (username,))}
        if request.document_id and not request.sandbox and request.document_id not in allowed:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document is not indexed")
        matches = await run_in_threadpool(search, vector, request.limit * 10, request.document_id)
        lexical = await run_in_threadpool(scroll, 10000, request.document_id)
        matches = hybrid(request.question, matches, lexical, request.limit * 3)
        if request.rerank:
            matches = await run_in_threadpool(rerank, request.question, matches)
        sources = [SearchResult(score=score, chunk=chunk) for score, chunk in matches if request.sandbox or chunk.document_id in allowed][:request.limit]
        if not sources:
            return ChatResponse(answer="I could not find evidence for that question.", sources=[])
        if request.llm_provider != "gemini":
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only Gemini is currently supported")
        response = await run_in_threadpool(answer, request.question, [item.chunk.model_dump() for item in sources], request.llm_model, request.llm_api_key)
        with connect() as database:
            database.execute("INSERT INTO conversations(username, question, answer) VALUES (?, ?, ?)", (username, request.question, response))
            database.commit()
        return ChatResponse(answer=response, sources=sources)
    except (EmbeddingError, RuntimeError) as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.get("/history", response_model=list[Conversation])
def history(username: str = Depends(current_user)) -> list[Conversation]:
    with connect() as database:
        rows = database.execute(
            "SELECT question, answer, created_at FROM conversations WHERE username = ? ORDER BY id DESC LIMIT 50",
            (username,),
        ).fetchall()
    return [Conversation.model_validate(dict(row)) for row in rows]


@router.delete("/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(username: str = Depends(current_user)) -> None:
    with connect() as database:
        database.execute("DELETE FROM conversations WHERE username = ?", (username,))
        database.commit()
