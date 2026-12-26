from typing import Optional, Union

from src.config import Settings, get_settings

from .jina_client import JinaEmbeddingsClient
from .local_client import LocalEmbeddingsClient

# Both clients expose the same async interface (embed_passages/embed_query).
EmbeddingsClient = Union[LocalEmbeddingsClient, JinaEmbeddingsClient]


def _make(settings: Settings) -> EmbeddingsClient:
    provider = (settings.embedding_provider or "local").lower()
    if provider == "jina":
        return JinaEmbeddingsClient(api_key=settings.jina_api_key)
    return LocalEmbeddingsClient(model_name=settings.local_embedding_model)


def make_embeddings_service(settings: Optional[Settings] = None) -> EmbeddingsClient:
    """Factory function to create embeddings service.

    Selects by ``EMBEDDING_PROVIDER``: "local" (default, sentence-transformers)
    or "jina" (cloud API, needs JINA_API_KEY).
    """
    if settings is None:
        settings = get_settings()
    return _make(settings)


def make_embeddings_client(settings: Optional[Settings] = None) -> EmbeddingsClient:
    """Factory function to create embeddings client. See make_embeddings_service."""
    if settings is None:
        settings = get_settings()
    return _make(settings)
