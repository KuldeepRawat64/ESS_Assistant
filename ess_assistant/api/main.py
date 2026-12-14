"""FastAPI service exposing ingestion, query and streaming query endpoints."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from .. import __version__
from ..config import Settings, get_settings
from ..pipeline import RAGPipeline
from ..tracing import tracer
from .schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse, Source

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ess_assistant.api")


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


Pipeline = Annotated[RAGPipeline, Depends(get_pipeline)]


def create_app(pipeline: RAGPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.pipeline = pipeline or RAGPipeline(settings)
        if not app.state.pipeline.ready:
            log.info("Index is empty; building it from %s", settings.data_dir)
            app.state.pipeline.index()
        yield
        tracer.flush()

    app = FastAPI(
        title="ESS Assistant",
        version=__version__,
        description="Retrieval-augmented assistant for HR and employee self-service documents.",
        lifespan=lifespan,
    )

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key")

    @app.get("/health", response_model=HealthResponse)
    def health(p: Pipeline) -> HealthResponse:
        return HealthResponse(
            status="ok" if p.ready else "empty_index",
            version=__version__,
            indexed_chunks=len(p.retriever.by_id),
            llm=f"{settings.llm_provider}:{p.llm.model_name}",
            retrieval_mode=settings.retrieval_mode,
            reranker=p.retriever.reranker is not None,
            tracing=tracer.enabled,
        )

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    def ingest(p: Pipeline) -> IngestResponse:
        stats = p.index()
        return IngestResponse(**stats.__dict__)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest, p: Pipeline) -> QueryResponse:
        start = time.perf_counter()
        result = p.answer(req.question, req.top_k)
        return QueryResponse(
            answer=result.answer,
            sources=[Source.from_scored(i, c) for i, c in enumerate(result.contexts, start=1)],
            trace_id=result.trace_id,
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    @app.post("/query/stream")
    def query_stream(req: QueryRequest, p: Pipeline) -> StreamingResponse:
        """Server-sent events: one ``sources`` event, then ``token`` events, then ``done``."""
        result = p.stream(req.question, req.top_k)

        def events() -> Iterator[str]:
            sources = [Source.from_scored(i, c).model_dump() for i, c in enumerate(result.contexts, 1)]
            yield _sse("sources", {"sources": sources, "trace_id": result.trace_id})
            try:
                for token in result.tokens:
                    yield _sse("token", {"token": token})
            except Exception as exc:  # surface model errors to the client instead of a dropped stream
                log.exception("Generation failed")
                yield _sse("error", {"detail": str(exc)})
                return
            yield _sse("done", {})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


app = create_app()
