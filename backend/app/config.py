from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded strictly from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = (
        "postgresql+psycopg://repolens:repolens_dev_password@localhost:5432/repolens"
    )

    # Providers
    embedding_provider: Literal["openai", "gemini", "ollama", "mock"] = "mock"
    llm_provider: Literal["openai", "gemini", "ollama", "mock"] = "mock"
    embedding_dimension: int = 768

    # Embedding throughput & free-tier rate limiting
    embedding_max_tokens_per_minute: int = 20_000
    embedding_max_items_per_minute: int = 60
    embedding_batch_size: int = 8
    embedding_max_concurrency: int = 1
    embedding_max_retries: int = 5

    # OpenAI
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # Gemini
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_chat_model: str = "gemini-3.8-flash"

    # LLM request timeout & bounded transient retry settings
    llm_request_timeout_seconds: float = 90.0
    llm_total_timeout_seconds: float = 210.0
    llm_max_retries: int = 2
    llm_retry_base_delay_seconds: float = 2.0

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"

    # Safe ingestion & chunking limits
    max_file_size_bytes: int = 200_000
    max_repo_files: int = 1500
    max_total_bytes: int = 25_000_000
    git_clone_timeout_seconds: int = 60
    chunk_max_lines: int = 100
    chunk_overlap_lines: int = 15
    chunk_max_chars: int = 3500
    top_k_default: int = 6

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
