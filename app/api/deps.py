from app.config.settings import get_settings, Settings
from services.rag_service import RAGService

_rag_service: RAGService | None = None


def get_app_settings() -> Settings:
    return get_settings()


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(get_settings())
    return _rag_service
