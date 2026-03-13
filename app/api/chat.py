from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import chat

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse, summary="Ask the student support chatbot")
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    **POST /api/v1/chat**

    Send a Vietnamese question and receive:
    - `answer` — LLM-generated, grounded in retrieved context
    - `retrieved_chunks` — the top-k source passages used
    - `scores` — per-chunk cosine-similarity scores (0–1)
    - `fallback_used` — `true` when no sufficiently relevant evidence was found
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
    return chat(request.question.strip())
