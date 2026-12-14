"""Hybrid retrieval: BM25 + dense vectors fused with reciprocal rank fusion, then reranked."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from .models import Chunk, ScoredChunk
from .providers import Embedder
from .tracing import Observation

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it my of on or the to what when where "
    "which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Combine ranked id lists: score(d) = sum over lists of 1 / (k + rank(d)), ranks from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class VectorIndex:
    """Chroma collection with embeddings computed by our own embedder."""

    def __init__(self, path: Path, collection: str, embedder: Embedder) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._name = collection
        self._embedder = embedder
        self._col = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(self._name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._col.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=self._embedder.embed_documents([c.text for c in batch]),
            )

    def count(self) -> int:
        return self._col.count()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        n = min(k, self.count())
        if n == 0:
            return []
        res = self._col.query(query_embeddings=[self._embedder.embed_query(query)], n_results=n)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0], strict=True)]


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # optional dependency: pip install .[rerank]

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return candidates
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        for c, s in zip(candidates, scores, strict=True):
            c.scores["rerank"] = float(s)
            c.score = float(s)
        return sorted(candidates, key=lambda c: c.score, reverse=True)


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: VectorIndex,
        mode: str = "hybrid",
        candidate_k: int = 20,
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.vectors = vectors
        self.mode = mode
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int = 4, parent: Observation | None = None) -> list[ScoredChunk]:
        span = (parent or Observation()).child(
            "retrieve", as_type="retriever", input=query, metadata={"mode": self.mode}
        )
        rankings: list[list[str]] = []
        stage: dict[str, dict[str, float]] = {}
        if self.mode in ("bm25", "hybrid"):
            hits = self.bm25.search(query, self.candidate_k)
            rankings.append([c.id for c, _ in hits])
            stage["bm25"] = {c.id: s for c, s in hits}
        if self.mode in ("vector", "hybrid"):
            hits_v = self.vectors.search(query, self.candidate_k)
            rankings.append([i for i, _ in hits_v])
            stage["vector"] = dict(hits_v)

        fused = reciprocal_rank_fusion(rankings, self.rrf_k)
        candidates = []
        for doc_id, score in fused.items():
            if doc_id not in self.by_id:
                continue
            per_stage = {name: s[doc_id] for name, s in stage.items() if doc_id in s}
            per_stage["rrf"] = score
            candidates.append(ScoredChunk(self.by_id[doc_id], score, per_stage))

        if self.reranker is not None:
            rerank_span = span.child("rerank", input={"candidates": len(candidates)})
            candidates = self.reranker.rerank(query, candidates)
            rerank_span.end(output=[c.score for c in candidates[:top_k]])
        results = candidates[:top_k]
        span.end(
            output=[
                {"source": r.chunk.source, "section": r.chunk.section, "score": r.score} for r in results
            ],
            metadata={"candidates": len(candidates), "reranked": self.reranker is not None},
        )
        return results


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([c.__dict__ for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8")


def load_saved_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        return []
    return [Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
