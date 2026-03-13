from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Student question in Vietnamese")


class RetrievedChunk(BaseModel):
    content: str
    source: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    scores: list[float] = Field(description="Relevance scores for each chunk (0-1, higher = better)")
    fallback_used: bool = Field(description="True when no sufficiently relevant context was found")
