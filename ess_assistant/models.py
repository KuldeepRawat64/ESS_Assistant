"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    section: str = ""
    page: int | None = None

    @property
    def metadata(self) -> dict:
        meta = {"source": self.source, "section": self.section}
        if self.page is not None:
            meta["page"] = self.page
        return meta


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)  # per-stage scores, for debugging


@dataclass
class Answer:
    question: str
    answer: str
    contexts: list[ScoredChunk]
    trace_id: str | None = None
