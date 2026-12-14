"""The RAG pipeline: index documents, retrieve context, generate a grounded, cited answer."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from .config import Settings
from .ingest import load_chunks
from .models import Answer, ScoredChunk
from .providers import ChatModel, Embedder, get_chat_model, get_embedder
from .retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    VectorIndex,
    load_saved_chunks,
    save_chunks,
)
from .tracing import Observation, tracer

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Employee Self Service (ESS) assistant. Answer HR and ESS portal questions \
using ONLY the numbered context passages. Be concise and specific: give numbers, limits and portal menu \
paths exactly as written. Cite the passages you used like [1] or [2]. If the context does not contain \
the answer, say you could not find it in the HR documents and suggest raising a Helpdesk ticket. \
Do not invent policy."""

NO_CONTEXT_ANSWER = (
    "I could not find this in the HR documents. Please raise a ticket under Helpdesk > New Ticket."
)


def format_context(contexts: list[ScoredChunk]) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        label = c.chunk.source + (f", p.{c.chunk.page}" if c.chunk.page else "")
        blocks.append(f"[{i}] ({label})\n{c.chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, contexts: list[ScoredChunk]) -> list[tuple[str, str]]:
    return [
        ("system", SYSTEM_PROMPT),
        ("human", f"Question: {question}\n\nContext:\n{format_context(contexts)}"),
    ]


@dataclass
class IndexStats:
    documents: int
    chunks: int
    seconds: float
    sources: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        llm: ChatModel | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.s = settings
        self.embedder = embedder or get_embedder(settings)
        self.llm = llm or get_chat_model(settings)
        self.vectors = VectorIndex(settings.index_dir / "chroma", settings.collection, self.embedder)
        self._reranker = reranker if reranker is not None else self._load_reranker()
        self.retriever = self._build_retriever(load_saved_chunks(self._chunks_path))

    @property
    def _chunks_path(self):
        return self.s.index_dir / "chunks.json"

    def _load_reranker(self) -> CrossEncoderReranker | None:
        if self.s.reranker == "none":
            return None
        try:
            return CrossEncoderReranker(self.s.reranker_model)
        except ImportError:
            log.warning("sentence-transformers not installed; reranking disabled (pip install '.[rerank]')")
            return None

    def _build_retriever(self, chunks) -> HybridRetriever:
        return HybridRetriever(
            chunks,
            self.vectors,
            mode=self.s.retrieval_mode,
            candidate_k=self.s.candidate_k,
            rrf_k=self.s.rrf_k,
            reranker=self._reranker,
        )

    @property
    def ready(self) -> bool:
        return bool(self.retriever.by_id)

    def index(self) -> IndexStats:
        start = time.perf_counter()
        chunks = load_chunks(self.s.data_dir, self.s.chunk_size, self.s.chunk_overlap)
        self.vectors.reset()
        self.vectors.add(chunks)
        save_chunks(chunks, self._chunks_path)
        self.retriever = self._build_retriever(chunks)
        sources = sorted({c.source for c in chunks})
        return IndexStats(len(sources), len(chunks), round(time.perf_counter() - start, 2), sources)

    def retrieve(
        self, question: str, top_k: int | None = None, parent: Observation | None = None
    ) -> list[ScoredChunk]:
        return self.retriever.retrieve(question, top_k or self.s.top_k, parent=parent)

    def stream(self, question: str, top_k: int | None = None) -> QueryStream:
        """Retrieve now; return the contexts plus a lazy token iterator for the answer.

        One Langfuse trace covers the request: a ``retrieve`` (and nested ``rerank``) observation,
        then a ``generate`` generation that ends when the token iterator is exhausted.
        """
        trace = tracer.trace(
            "ess-query",
            input=question,
            metadata={"retrieval_mode": self.s.retrieval_mode, "reranker": self.s.reranker},
        )
        contexts = self.retrieve(question, top_k, parent=trace)
        return QueryStream(contexts, self._tokens(question, contexts, trace), trace.trace_id)

    def _tokens(self, question: str, contexts: list[ScoredChunk], trace: Observation) -> Iterator[str]:
        if not contexts:
            trace.end(output=NO_CONTEXT_ANSWER)
            yield NO_CONTEXT_ANSWER
            return
        messages = build_messages(question, contexts)
        gen = trace.child(
            "generate",
            as_type="generation",
            model=self.llm.model_name,
            input=[{"role": r, "content": c} for r, c in messages],
        )
        parts: list[str] = []
        started = time.perf_counter()
        first_token_at: float | None = None
        try:
            for token in self.llm.stream(messages):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(token)
                yield token
        except Exception as exc:
            gen.end(level="ERROR", status_message=str(exc))
            trace.end(level="ERROR", status_message=str(exc))
            raise
        text = "".join(parts)
        ttft = round((first_token_at or time.perf_counter()) - started, 3)
        gen.end(output=text, metadata={"time_to_first_token_s": ttft})
        trace.end(output=text)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        result = self.stream(question, top_k)
        text = "".join(result.tokens).strip()
        return Answer(question=question, answer=text, contexts=result.contexts, trace_id=result.trace_id)


@dataclass
class QueryStream:
    contexts: list[ScoredChunk]
    tokens: Iterator[str]
    trace_id: str | None = None
