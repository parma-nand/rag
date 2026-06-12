from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Production RAG API"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    hf_token: str = Field(default="", alias="HF_TOKEN")

    model_name: str = Field(default="gpt-4o-mini", alias="MODEL_NAME")
    embedding_provider: str = Field(default="openai", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="text-embedding-3-large", alias="EMBEDDING_MODEL")
    hf_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="HF_EMBEDDING_MODEL")

    vector_db: str = Field(default="qdrant", alias="VECTOR_DB")
    vector_db_url: str = Field(default="http://localhost:6333", alias="VECTOR_DB_URL")
    vector_db_collection: str = Field(default="rag_chunks", alias="VECTOR_DB_COLLECTION")

    reranker_provider: str = Field(default="cross_encoder", alias="RERANKER_PROVIDER")
    cross_encoder_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="CROSS_ENCODER_MODEL")

    ocr_provider: str = Field(default="tesseract", alias="OCR_PROVIDER")

    chunk_strategy: str = Field(default="recursive", alias="CHUNK_STRATEGY")
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=8, alias="TOP_K")
    upload_dir: str = Field(default="./data/uploads", alias="UPLOAD_DIR")
    max_upload_size_mb: int = Field(default=100, alias="MAX_UPLOAD_SIZE_MB")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
