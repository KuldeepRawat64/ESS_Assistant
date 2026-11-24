from __future__ import annotations

from pathlib import Path

import pytest

from ess_assistant.config import Settings
from ess_assistant.pipeline import RAGPipeline

DATA = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        embedding_provider="fake",
        data_dir=DATA,
        index_dir=tmp_path / "index",
        reranker="none",
        top_k=4,
    )


@pytest.fixture
def pipeline(settings: Settings) -> RAGPipeline:
    p = RAGPipeline(settings)
    p.index()
    return p
