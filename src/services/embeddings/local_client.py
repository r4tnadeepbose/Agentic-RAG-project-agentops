import asyncio
import logging
import threading
from typing import List

logger = logging.getLogger(__name__)


class LocalEmbeddingsClient:
    """Local embeddings via sentence-transformers (free, offline, no API key).

    Drop-in replacement for JinaEmbeddingsClient: same async interface
    (``embed_passages`` / ``embed_query``). The model is downloaded once
    from HuggingFace on first use and then cached on disk.

    The embedding dimension depends on the model — it MUST match
    ``OPENSEARCH__VECTOR_DIMENSION`` in .env (index mapping). Default
    model BAAI/bge-small-en-v1.5 produces 384-dim vectors.
    """

    # BGE models are trained with an instruction prefix on the query side.
    _QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        logger.info(f"Local embeddings client configured (model={model_name})")

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info(f"Loading local embedding model {self.model_name!r} (first run downloads it)...")
                    self._model = SentenceTransformer(self.model_name, device="cpu")
                    logger.info(f"Local embedding model ready (dim={self.dimension})")
        return self._model

    @property
    def dimension(self) -> int:
        return int(self._load_model().get_sentence_embedding_dimension())

    def _encode(self, texts: List[str], is_query: bool) -> List[List[float]]:
        model = self._load_model()
        if is_query and "bge" in self.model_name.lower():
            texts = [self._QUERY_PREFIX + t for t in texts]
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    async def embed_passages(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Embed text passages for indexing (CPU-bound; run off the event loop)."""
        if not texts:
            return []
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_embeddings = await asyncio.to_thread(self._encode, batch, False)
            embeddings.extend(batch_embeddings)
        logger.debug(f"Locally embedded {len(texts)} passages")
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        """Embed a search query."""
        result = await asyncio.to_thread(self._encode, [query], True)
        return result[0]

    async def close(self):
        """No-op: local model holds no network connections to release."""

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
