"""
Chat service — orchestrates retrieval + generation.

This thin service layer is the single entry point for the chat logic.
TODO: Replace with an agent pipeline (e.g., ReAct / tool-calling) once
      multi-step reasoning or external tool access is required.
"""
from app.rag.generator import generate
from app.rag.retriever import retrieve
from app.schemas.chat import ChatResponse, RetrievedChunk


def chat(question: str) -> ChatResponse:
    """Run the full RAG pipeline for a student question."""
    docs_with_scores = retrieve(question)
    answer, fallback_used = generate(question, docs_with_scores)

    retrieved_chunks = [
        RetrievedChunk(
            content=doc.page_content,
            source=doc.metadata.get("source", "unknown"),
            relevance_score=round(score, 4),
        )
        for doc, score in docs_with_scores
    ]

    return ChatResponse(
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        scores=[round(score, 4) for _, score in docs_with_scores],
        fallback_used=fallback_used,
    )
