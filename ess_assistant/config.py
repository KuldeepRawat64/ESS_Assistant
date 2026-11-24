"""Runtime configuration, read from environment variables (prefix ``ESS_``) or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ESS_", env_file=".env", extra="ignore")

    # Providers. "fake" is deterministic and offline; it is used by tests and CI.
    llm_provider: Literal["ollama", "openai", "azure", "fake"] = "ollama"
    embedding_provider: Literal["ollama", "openai", "azure", "sentence-transformers", "fake"] = "ollama"
    llm_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.1

    # Corpus and index
    data_dir: Path = Path("data/sample")
    index_dir: Path = Path(".index")
    collection: str = "ess-docs"
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    candidate_k: int = 20  # candidates fetched from each retriever before fusion
    rrf_k: int = 60  # reciprocal rank fusion constant
    reranker: Literal["none", "cross-encoder"] = "cross-encoder"
    reranker_model: str = "BAAI/bge-reranker-base"
    top_k: int = 4  # chunks passed to the LLM

    # API: when set, /ingest requires the header "X-API-Key: <value>"
    api_key: str | None = None

    # Tracing (Langfuse reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST itself)
    tracing: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
