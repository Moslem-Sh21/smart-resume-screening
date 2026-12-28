from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    app_name: str = "Smart Resume Screening"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)

    postgres_db: str = "smart_resume_screening"
    postgres_user: str = "resume_user"
    postgres_password: str = "change_me"
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    max_upload_size_mb: int = Field(default=10, ge=1, le=100)
    allowed_file_types: str = "pdf,docx"

    docling_artifacts_path: Path = (
        Path.home() / ".cache" / "docling" / "models"
    )

    embedding_model: str = Field(
        default="BAAI/bge-m3",
        min_length=1,
    )
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(
        default=8,
        ge=1,
    )

    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L6-v2",
        min_length=1,
    )
    reranker_device: str = "cpu"
    reranker_batch_size: int = Field(
        default=8,
        ge=1,
    )

    nli_model: str = Field(
        default="cross-encoder/nli-deberta-v3-small",
        min_length=1,
    )
    nli_device: str = Field(default="cpu", min_length=1)
    nli_batch_size: int = Field(default=8, ge=1)
    nli_max_length: int = Field(default=512, ge=8, le=512)

    llm_provider: Literal[
        "disabled", "openai", "gemini"
    ] = "disabled"

    llm_openai_model: str = Field(
        default="gpt-6.2-sol",
        min_length=1,
    )

    llm_gemini_model: str = Field(
        default="gemini-4-neon",
        min_length=1,
    )

    llm_reasoning_effort: Literal[
        "low", "medium", "high"
    ] = "medium"

    llm_max_output_tokens: int = Field(
        default=4096,
        ge=256,
        le=16384,
    )

    llm_timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=600,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    @property
    def allowed_file_extensions(self) -> set[str]:
        return {
            extension.strip().lower()
            for extension in self.allowed_file_types.split(",")
            if extension.strip()
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
