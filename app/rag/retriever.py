"""
Retriever module.

Wraps the Chroma vector store and returns the top-k most relevant document
chunks together with cosine-similarity relevance scores in [0, 1].
"""
import logging
from functools import lru_cache
from typing import List, Tuple

from langchain_core.documents import Document

from app.core.config import settings
from app.rag.indexer import build_chroma_index, get_embeddings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_vectorstore():
    """Lazy-load and cache the Chroma vector store (loaded once per process)."""
    return build_chroma_index()


def retrieve(query: str, k: int = None) -> List[Tuple[Document, float]]:
    """Return the top-k chunks most relevant to *query*.

    Returns:
        List of (Document, relevance_score) sorted descending by relevance.
        relevance_score ∈ [0, 1] — higher means more similar to the query.

    Note:
        Chroma's similarity_search_with_score returns cosine *distance* where
        distance = 1 − cosine_similarity.  We convert to relevance so that
        callers always work with an intuitive "higher = better" value.
    """
    k = k or settings.TOP_K
    vectorstore = _get_vectorstore()

    raw_results = vectorstore.similarity_search_with_score(query, k=k)

    results: List[Tuple[Document, float]] = []
    for doc, distance in raw_results:
        # Clamp to [0, 1] for safety (floating-point edge cases)
        relevance = max(0.0, min(1.0, 1.0 - float(distance)))
        results.append((doc, relevance))

    # Sort highest relevance first
    results.sort(key=lambda x: x[1], reverse=True)

    logger.debug(
        "Retrieved %d chunks for query '%s…' | top score=%.3f",
        len(results),
        query[:50],
        results[0][1] if results else 0.0,
    )
    return results
