from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DOCFORGE_",
        extra="ignore",
    )

    environment: str = Field(default="development", min_length=1)
    log_level: str = Field(default="INFO", min_length=1)

    openai_base_url: str = Field(default="http://localhost:8080/v1", min_length=1)
    openai_api_key: str = Field(default="local-development-key", min_length=1)
    llm_model: str = Field(default="qwen2.5-3b-instruct-q4_k_m", min_length=1)

    qdrant_url: str = Field(default="http://localhost:6333", min_length=1)
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = Field(
        default="docforge-pages",
        min_length=1,
        validation_alias=AliasChoices(
            "DOCFORGE_QDRANT_COLLECTION_NAME",
            "DOCFORGE_QDRANT_COLLECTION",
        ),
    )

    colpali_model_name: str = Field(
        default="vidore/colqwen2-v1.0",
        min_length=1,
    )
    compute_device: str = Field(default="cpu", min_length=1)

    data_dir: Path = Path("data")
    corpus_dir: Path = Path("data/corpus")
    templates_dir: Path = Path("data/templates")
    exports_dir: Path = Path("data/exports")


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""

    return Settings()
