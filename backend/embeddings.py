"""Local embedding provider using sentence-transformers.

Runs entirely locally — no API key required, no cost.
Uses the all-MiniLM-L6-v2 model: lightweight (80MB), fast,
and high quality for semantic similarity tasks.
"""

from typing import List, Union
import logging

from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)

# Model name — 80MB, runs on CPU, no GPU needed
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2 output dim


class EmbeddingProvider:
    """Wraps sentence-transformers to provide text embeddings locally.

    The model is loaded once and reused across calls (singleton pattern
    via module-level instance). Thread-safe for read-only inference.

    Example::

        provider = EmbeddingProvider()
        vectors = provider.embed(["Hello world", "Another sentence"])
        print(vectors.shape)  # (2, 384)
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        """Load the sentence-transformer model.

        Args:
            model_name: HuggingFace model identifier. Defaults to all-MiniLM-L6-v2.
        """
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.model_name = model_name
        # get_embedding_dimension() is the new API; fall back to old name for older versions
        try:
            self.dimension = self._model.get_embedding_dimension()
        except AttributeError:
            self.dimension = self._model.get_sentence_embedding_dimension()
        logger.info(
            "Embedding model loaded. Dimension=%d", self.dimension
        )

    def embed(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Embed one or more texts into dense float32 vectors.

        Args:
            texts: A single string or list of strings to embed.
            batch_size: Batch size for encoding. Larger = faster on GPU, smaller = less RAM.
            show_progress: Whether to show a tqdm progress bar.

        Returns:
            NumPy array of shape (N, dimension) where N is the number of texts.
            Single-string input returns shape (1, dimension).
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors: np.ndarray = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalize for cosine similarity via dot product
        )
        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string and return a Python list of floats.

        Convenience wrapper for single-query retrieval use-cases.

        Args:
            query: The query string to embed.

        Returns:
            List of float values representing the embedding vector.
        """
        vector = self.embed(query)
        return vector[0].tolist()


# Module-level singleton — loaded once, reused everywhere
_provider_instance: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    """Return the module-level singleton EmbeddingProvider (lazy-loaded).

    Returns:
        The shared EmbeddingProvider instance.
    """
    global _provider_instance
    if _provider_instance is None:
        _provider_instance = EmbeddingProvider()
    return _provider_instance
