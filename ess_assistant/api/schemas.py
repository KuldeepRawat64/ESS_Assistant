from __future__ import annotations

from pydantic import BaseModel, Field

from ..models import ScoredChunk


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["How many casual leaves do I get?"])
    top_k: int | None = Field(None, ge=1, le=10)


class Source(BaseModel):
    rank: int
    source: str
    section: str
    page: int | None = None
    score: float
    text: str

    @classmethod
    def from_scored(cls, rank: int, c: ScoredChunk) -> Source:
        return cls(
            rank=rank,
            source=c.chunk.source,
            section=c.chunk.section,
            page=c.chunk.page,
            score=round(c.score, 4),
            text=c.chunk.text,
        )


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    trace_id: str | None = None
    latency_ms: int


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    seconds: float
    sources: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_chunks: int
    llm: str
    retrieval_mode: str
    reranker: bool
    tracing: bool
