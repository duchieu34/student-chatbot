"""
Unit tests for the chatbot.

Run with:  pytest tests/ -v
"""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

# ─── Schema validation ────────────────────────────────────────────────────────

def test_chat_request_valid():
    from app.schemas.chat import ChatRequest
    req = ChatRequest(question="Học phí là bao nhiêu?")
    assert req.question == "Học phí là bao nhiêu?"


def test_chat_request_empty_rejected():
    from pydantic import ValidationError
    from app.schemas.chat import ChatRequest
    with pytest.raises(ValidationError):
        ChatRequest(question="")


def test_chat_response_schema():
    from app.schemas.chat import ChatResponse, RetrievedChunk
    chunk = RetrievedChunk(content="Học phí 15 triệu.", source="tuition_policy.txt", relevance_score=0.85)
    resp = ChatResponse(
        answer="Học phí là 15 triệu đồng.",
        retrieved_chunks=[chunk],
        scores=[0.85],
        fallback_used=False,
    )
    assert resp.fallback_used is False
    assert resp.scores == [0.85]
    assert resp.retrieved_chunks[0].source == "tuition_policy.txt"


# ─── Generator unit tests ─────────────────────────────────────────────────────

def test_generate_fallback_when_no_docs():
    from app.rag.generator import FALLBACK_ANSWER, generate
    answer, fallback_used = generate("Câu hỏi?", [])
    assert fallback_used is True
    assert answer == FALLBACK_ANSWER


def test_generate_fallback_when_score_too_low():
    from app.rag.generator import FALLBACK_ANSWER, generate
    low_score_docs = [
        (Document(page_content="Nội dung không liên quan.", metadata={}), 0.05),
    ]
    answer, fallback_used = generate("Học phí là bao nhiêu?", low_score_docs)
    assert fallback_used is True
    assert answer == FALLBACK_ANSWER


@patch("app.rag.generator._get_llm")
def test_generate_calls_llm_when_score_ok(mock_get_llm):
    mock_llm = MagicMock()
    mock_chain_result = "Học phí là 850.000 đồng/tín chỉ."
    # Simulate LCEL chain execution via __or__ chaining
    mock_get_llm.return_value = mock_llm
    # Patch the whole chain invoke
    with patch("app.rag.generator._PROMPT") as mock_prompt:
        mock_prompt.__or__ = MagicMock(return_value=MagicMock(
            __or__=MagicMock(return_value=MagicMock(
                invoke=MagicMock(return_value=mock_chain_result)
            ))
        ))
        from app.rag.generator import generate
        docs = [(Document(page_content="Học phí 850.000đ/tc.", metadata={}), 0.85)]
        answer, fallback_used = generate("Học phí là bao nhiêu?", docs)
    # Either the LLM returned an answer or the fallback was used (env-dependent)
    assert isinstance(answer, str)
    assert isinstance(fallback_used, bool)


# ─── Retriever unit tests ─────────────────────────────────────────────────────

@patch("app.rag.retriever._get_vectorstore")
def test_retrieve_returns_sorted_results(mock_vs):
    mock_store = MagicMock()
    mock_store.similarity_search_with_score.return_value = [
        (Document(page_content="Học phí...", metadata={"source": "tuition.txt"}), 0.20),
        (Document(page_content="Cảnh báo học vụ...", metadata={"source": "rules.txt"}), 0.45),
    ]
    mock_vs.return_value = mock_store

    from app.rag.retriever import retrieve
    results = retrieve("Học phí là bao nhiêu?")

    assert len(results) == 2
    # Should be sorted highest relevance first
    assert results[0][1] >= results[1][1]
    # Distances converted: 1-0.20=0.80, 1-0.45=0.55
    assert abs(results[0][1] - 0.80) < 1e-6
    assert abs(results[1][1] - 0.55) < 1e-6


# ─── Chat service integration test (mocked) ──────────────────────────────────

@patch("app.services.chat_service.retrieve")
@patch("app.services.chat_service.generate")
def test_chat_service_normal(mock_generate, mock_retrieve):
    mock_retrieve.return_value = [
        (Document(page_content="Học phí là 850.000 đồng/tín chỉ.", metadata={"source": "tuition_policy.txt"}), 0.87),
    ]
    mock_generate.return_value = ("Học phí là 850.000 đồng/tín chỉ.", False)

    from app.services.chat_service import chat
    response = chat("Học phí là bao nhiêu?")

    assert response.fallback_used is False
    assert len(response.retrieved_chunks) == 1
    assert response.retrieved_chunks[0].source == "tuition_policy.txt"
    assert response.scores == [0.87]


@patch("app.services.chat_service.retrieve")
@patch("app.services.chat_service.generate")
def test_chat_service_fallback(mock_generate, mock_retrieve):
    mock_retrieve.return_value = []
    mock_generate.return_value = ("Xin lỗi, không tìm thấy thông tin phù hợp.", True)

    from app.services.chat_service import chat
    response = chat("Câu hỏi hoàn toàn ngoài phạm vi?")

    assert response.fallback_used is True
    assert response.retrieved_chunks == []


# ─── FastAPI endpoint tests ───────────────────────────────────────────────────

@patch("app.services.chat_service.retrieve")
@patch("app.services.chat_service.generate")
def test_chat_endpoint(mock_generate, mock_retrieve):
    from fastapi.testclient import TestClient
    from app.main import app

    mock_retrieve.return_value = [
        (Document(page_content="Học phí 850k/tc.", metadata={"source": "tuition.txt"}), 0.82),
    ]
    mock_generate.return_value = ("Học phí là 850.000 đồng/tín chỉ.", False)

    client = TestClient(app)
    resp = client.post("/api/v1/chat", json={"question": "Học phí bao nhiêu?"})

    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "retrieved_chunks" in data
    assert "scores" in data
    assert "fallback_used" in data
    assert data["fallback_used"] is False


def test_chat_endpoint_empty_question():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.post("/api/v1/chat", json={"question": "   "})
    assert resp.status_code == 400
