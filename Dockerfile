# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# EXTRAS=rerank installs sentence-transformers for the cross-encoder reranker (adds torch, a large image).
# Build with --build-arg EXTRAS= for a slim image that runs hybrid search without reranking.
ARG EXTRAS=rerank

COPY pyproject.toml README.md ./
COPY ess_assistant ./ess_assistant
RUN if [ -n "$EXTRAS" ]; then pip install ".[${EXTRAS}]"; else pip install .; fi

COPY data ./data

RUN useradd --create-home --uid 1000 app && mkdir -p /app/.index /app/.cache && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "ess_assistant.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
