import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    APP_NAME: str = "Talentscreen RAG"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"
    
    # LLM Configurations
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"
    GEMINI_API_KEY: Optional[str] = os.environ.get("GEMINI_API_KEY", None)
    
    # Vector DB (Milvus)
    MILVUS_ADDRESS: str = "milvus_local.db"
    MILVUS_TOKEN: str = ""
    MILVUS_COLLECTION_NAME: str = "talentscreen_candidates"
    
    # Metadata Store (PostgreSQL / SQLite)
    POSTGRES_URL: str = "sqlite:///metadata.db"
    
    # Cache Store (Redis)
    REDIS_URL: str = "none"  # "none" to use Python Dict mock cache in dev
    
    # NLP / ML Config
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANK_TOP_K: int = 5
    CONFIDENCE_THRESHOLD: float = 0.3

    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
