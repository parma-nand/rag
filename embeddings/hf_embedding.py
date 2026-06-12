from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config.settings import Settings
from embeddings.base import EmbeddingProvider


class HFEmbeddingProvider(EmbeddingProvider):
    def __init__(self, settings: Settings):
        self.settings = settings

    def client(self):
        return HuggingFaceEmbeddings(model_name=self.settings.hf_embedding_model)
