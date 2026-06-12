from app.config.settings import Settings
from embeddings.base import EmbeddingProvider
from embeddings.hf_embedding import HFEmbeddingProvider
from embeddings.openai_embedding import OpenAIEmbeddingProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider.lower() == "openai":
        return OpenAIEmbeddingProvider(settings)
    return HFEmbeddingProvider(settings)
