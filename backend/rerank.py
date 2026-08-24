"""Cross-encoder re-ranking module for improved RAG precision.

Retrieves top-N candidates from ChromaDB (broad recall), then re-ranks
them using a cross-encoder model for higher precision before passing to the LLM.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- ~65MB, runs locally on CPU
- Trained on MS MARCO passage retrieval — well-suited for Q&A re-ranking
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker_instance = None


def _get_reranker():
    """Lazy-load the cross-encoder model (singleton)."""
    global _reranker_instance
    if _reranker_instance is None:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading cross-encoder reranker: %s", _RERANKER_MODEL_NAME)
            _reranker_instance = CrossEncoder(_RERANKER_MODEL_NAME)
            logger.info("Cross-encoder reranker loaded.")
        except Exception as exc:
            logger.warning("Could not load cross-encoder reranker: %s", exc)
            _reranker_instance = None
    return _reranker_instance


def rerank_chunks(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Re-rank retrieved chunks using a cross-encoder model.

    If the cross-encoder is unavailable, falls back to returning the
    top-k chunks as-is (sorted by existing cosine similarity score).

    Args:
        query: The user's question string.
        chunks: List of retrieval result dicts (from VectorStore.query()).
        top_k: Number of top-ranked chunks to return.

    Returns:
        Re-ranked and truncated list of chunk dicts, each updated with
        a "rerank_score" key containing the cross-encoder score.
    """
    if not chunks:
        return []

    reranker = _get_reranker()

    if reranker is None:
        logger.warning("Reranker unavailable — returning top-%d by cosine score.", top_k)
        return sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)[:top_k]

    # Build (query, passage) pairs for the cross-encoder
    pairs = [(query, chunk["text"]) for chunk in chunks]

    try:
        scores = reranker.predict(pairs)
    except Exception as exc:
        logger.warning("Cross-encoder scoring failed: %s — falling back to cosine.", exc)
        return sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)[:top_k]

    # Attach rerank scores and sort descending
    ranked = sorted(
        [
            {**chunk, "rerank_score": float(score)}
            for chunk, score in zip(chunks, scores)
        ],
        key=lambda c: c["rerank_score"],
        reverse=True,
    )

    logger.info(
        "Re-ranked %d chunks -> top-%d. Top rerank score: %.4f",
        len(chunks), top_k, ranked[0]["rerank_score"] if ranked else 0,
    )
    return ranked[:top_k]
