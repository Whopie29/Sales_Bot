"""
Centralized configuration management using Pydantic Settings.

Loads environment variables from `.env` (never hardcoded) and validates
required directories and OpenAI API key availability before LLM/embedding calls.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # OpenAI / GenAI-Compatible LLM and Embeddings
    OPENAI_BASE_URL: str = Field(default="")
    OPENAI_API_KEY: str = Field(default="", repr=False)
    OPENAI_MODEL: str = Field(default="gpt-5")
    EMBEDDING_MODEL: str = Field(default="amazon.titan-embed-text-v2:0")
    # Optional fallback aliases if exported externally
    GENAI_BASE_URL: str = Field(default="")
    GENAI_API_KEY: str = Field(default="", repr=False)
    BASE_URL: str = Field(default="")
    OPENAI_EMBEDDING_MODEL: str = Field(default="")

    # Local Storage Paths
    DATABASE_URL: str = Field(default="sqlite:///./data/database/sales.db")
    FAISS_INDEX_PATH: str = Field(default="./data/vector_store")
    DOCUMENTS_PATH: str = Field(default="./data/documents")
    REPORTS_PATH: str = Field(default="./data/reports")
    CHECKPOINT_DB_PATH: str = Field(default="./data/database/checkpoints.db")

    # Application Environment
    APP_ENV: str = Field(default="development")
    LOG_LEVEL: str = Field(default="INFO")
    APPLICATION_NAME: str = Field(default="Sales Insights Assistant")

    # Backend API Security & Networking
    BACKEND_API_KEY: str = Field(default="sales-insights-local-key", repr=False)
    BACKEND_HOST: str = Field(default="127.0.0.1")
    BACKEND_PORT: int = Field(default=8000)
    BACKEND_URL: str = Field(default="http://localhost:8000")
    ALLOWED_ORIGINS: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501"
    )

    # RAG & SQL Safety Guardrails
    CHUNK_SIZE: int = Field(default=800, ge=100, le=4000)
    CHUNK_OVERLAP: int = Field(default=120, ge=0, le=1000)
    RETRIEVER_TOP_K: int = Field(default=4, ge=1, le=20)
    SQL_MAX_ROWS: int = Field(default=100, ge=1, le=1000)
    SQL_TIMEOUT_SECONDS: int = Field(default=5, ge=1, le=30)

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a relative path against the project root."""
        path = Path(raw_path)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @property
    def sqlite_db_path(self) -> Path:
        """Return the filesystem path for the main SQLite database."""
        prefix = "sqlite:///"
        raw = self.DATABASE_URL
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
        return self.resolve_path(raw)

    @property
    def faiss_dir(self) -> Path:
        """Return the resolved path for the local FAISS vector store."""
        return self.resolve_path(self.FAISS_INDEX_PATH)

    @property
    def documents_dir(self) -> Path:
        """Return the resolved path for policy PDF documents."""
        return self.resolve_path(self.DOCUMENTS_PATH)

    @property
    def reports_dir(self) -> Path:
        """Return the resolved path for generated Markdown/PDF reports."""
        return self.resolve_path(self.REPORTS_PATH)

    @property
    def checkpoint_db_path(self) -> Path:
        """Return the resolved path for LangGraph SQLite checkpoints."""
        return self.resolve_path(self.CHECKPOINT_DB_PATH)

    @property
    def allowed_origins_list(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        return [
            origin.strip()
            for origin in self.ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]

    @property
    def effective_api_key(self) -> str:
        """Return configured API key from OPENAI_API_KEY (or fallback GENAI_API_KEY)."""
        return (self.OPENAI_API_KEY or self.GENAI_API_KEY or "").strip()

    @property
    def effective_base_url(self) -> Optional[str]:
        """Return configured OpenAI-compatible base URL if set, else None."""
        raw = (self.OPENAI_BASE_URL or self.GENAI_BASE_URL or self.BASE_URL or "").strip()
        return raw or None

    @property
    def effective_embedding_model(self) -> str:
        """Return configured embedding model name."""
        return (
            self.EMBEDDING_MODEL
            or self.OPENAI_EMBEDDING_MODEL
            or "amazon.titan-embed-text-v2:0"
        ).strip()

    def has_valid_openai_key(self) -> bool:
        """Check whether an OpenAI API key appears configured."""
        key = self.effective_api_key
        if not key:
            return False
        lowered = key.lower()
        placeholders = ("your-api-key", "your_openai_api_key", "changeme", "xxx")
        return not any(p in lowered for p in placeholders)

    def validate_openai_key(self) -> None:
        """Raise a clear ValueError if the OpenAI API key is missing or invalid."""
        if not self.has_valid_openai_key():
            raise ValueError(
                "OPENAI_API_KEY is missing or invalid. Please set a valid "
                "OPENAI_API_KEY in your .env file before invoking LLM or embedding models."
            )

    def ensure_directories(self) -> None:
        """Create required local data and log directories if they do not exist."""
        for directory in (
            self.sqlite_db_path.parent,
            self.faiss_dir,
            self.documents_dir,
            self.reports_dir,
            self.checkpoint_db_path.parent,
            PROJECT_ROOT / "logs",
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    cfg = Settings()
    cfg.ensure_directories()
    return cfg


settings = get_settings()
