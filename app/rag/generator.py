"""
Answer generator.

Combines retrieved context with the student's question via a Vietnamese
prompt and an LLM.  Returns a canned fallback answer when evidence is weak
to avoid hallucination.

TODO: Replace the simple chain with a ReAct agent or tool-calling agent
      once the knowledge base matures and multi-step reasoning is needed.
"""
import logging
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FALLBACK_ANSWER = (
    "Xin lỗi, tôi không tìm thấy thông tin phù hợp để trả lời câu hỏi này. "
    "Vui lòng liên hệ phòng ban liên quan hoặc truy cập trang web chính thức "
    "của nhà trường để được hỗ trợ thêm."
)

# System + human turn prompt in Vietnamese
_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Bạn là trợ lý hỗ trợ sinh viên của trường đại học. "
                "Chỉ trả lời dựa trên thông tin trong phần <context> bên dưới. "
                "Nếu context không đủ để trả lời, hãy nói rõ điều đó. "
                "Trả lời bằng tiếng Việt, ngắn gọn và chính xác."
            ),
        ),
        (
            "human",
            "<context>\n{context}\n</context>\n\nCâu hỏi: {question}",
        ),
    ]
)


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _get_llm():
    """Instantiate the configured LLM.

    TODO: Add Anthropic Claude, Google Gemini, or a local GGUF model provider.
    """
    if settings.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0,
            api_key=settings.OPENAI_API_KEY or None,
        )

    if settings.LLM_PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama  # noqa: PLC0415

        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.LLM_PROVIDER}'. "
        "Set LLM_PROVIDER to 'openai' or 'ollama' in your .env file."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(
    question: str,
    docs_with_scores: List[Tuple[Document, float]],
) -> Tuple[str, bool]:
    """Generate a grounded answer from retrieved context.

    Args:
        question:        The student's question.
        docs_with_scores: Output of ``retrieve()``.

    Returns:
        (answer_text, fallback_used)
    """
    if not docs_with_scores:
        return FALLBACK_ANSWER, True

    best_score = max(score for _, score in docs_with_scores)
    if best_score < settings.MIN_RELEVANCE_SCORE:
        logger.info(
            "Best relevance %.3f < threshold %.3f — returning fallback answer.",
            best_score,
            settings.MIN_RELEVANCE_SCORE,
        )
        return FALLBACK_ANSWER, True

    # Build context block, separated by lightweight markers
    context = "\n\n---\n\n".join(doc.page_content for doc, _ in docs_with_scores)

    try:
        llm = _get_llm()
        chain = _PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})
        return answer.strip(), False
    except Exception as exc:
        logger.error("LLM generation failed: %s", exc)
        return FALLBACK_ANSWER, True
