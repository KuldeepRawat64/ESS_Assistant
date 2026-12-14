# ESS Assistant

A retrieval-augmented (RAG) assistant that answers employee questions about HR policy and the
Employee Self Service (ESS) portal, such as leave rules, salary advances, travel claims and payroll,
with cited sources.

It started as a set of local prototype scripts (Python, LangChain, Llama 3.2 via Ollama, ChromaDB
semantic search; kept in [`legacy/`](legacy/)). Version 0.2 rebuilds it as a service:

- **Hybrid retrieval**: BM25 keyword search and Chroma dense vectors, fused with reciprocal rank fusion
- **Cross-encoder reranking** of the fused candidates (`BAAI/bge-reranker-base`)
- **FastAPI service** with JSON and server-sent-event streaming endpoints, Pydantic schemas and health checks
- **Docker / docker-compose** stack with Ollama, so it runs fully locally
- **Langfuse tracing**: one trace per request, with retrieval, rerank and generation observations
- **Evaluation**: a 32-question golden set with passage-level retrieval metrics and RAGAS end-to-end scoring
- **Tests and CI**: pytest suite that runs offline with deterministic fake providers, ruff, GitHub Actions

The model layer is pluggable: Ollama (default, local), OpenAI or Azure OpenAI.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        D[PDF / Markdown / text] --> S[Section-aware chunker<br/>heading path + overlap]
        S --> E[Embeddings<br/>nomic-embed-text]
        E --> V[(Chroma)]
        S --> B[(BM25 index)]
    end
    subgraph Query
        Q[Question] --> B2[BM25 top 20]
        Q --> V2[Vector top 20]
        B2 --> F[Reciprocal rank fusion]
        V2 --> F
        F --> R[Cross-encoder rerank]
        R --> K[Top 4 passages]
        K --> L[LLM<br/>Llama 3.2 / GPT / Azure]
        L --> A[Streamed answer + citations]
    end
    V -.-> V2
    B -.-> B2
    Q -.trace.-> LF[(Langfuse)]
```

Design notes:

- **Why hybrid?** HR questions mix exact terms ("G3", "INR 500", "Payroll > Payslips") with paraphrase
  ("can I carry over my leave?"). BM25 handles the exact tokens, embeddings handle paraphrase, and RRF
  merges them without needing to calibrate the two score scales.
- **Why rerank?** A cross-encoder reads the question and passage together, which fixes ordering mistakes
  that both first-stage retrievers make, at the cost of some latency on about 20 candidates.
- **Section-aware chunking:** every chunk is prefixed with its heading path
  (`Leave Policy > 4. Sick Leave`), so short policy clauses keep their context for both retrievers.
- **Grounded prompt:** the model answers only from numbered passages, cites them, and says when the
  documents don't cover a question instead of guessing.
- **Tracing that survives streaming:** observations are created explicitly (parent to child) rather than
  through context-local decorators, because streamed responses are consumed across threads.

## Quick start

### Docker (fully local)

```bash
cp .env.example .env
docker compose up --build
# first start pulls llama3.2 and nomic-embed-text into the Ollama volume
curl -s localhost:8000/health
```

### Local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rerank,dev]"
ollama pull llama3.2 && ollama pull nomic-embed-text
ess ingest
ess ask "How many days of casual leave do I get?"
ess serve            # http://localhost:8000/docs
```

To use Azure OpenAI instead, set `ESS_LLM_PROVIDER=azure`, `ESS_LLM_MODEL=<deployment>`,
`ESS_EMBEDDING_PROVIDER=azure`, `ESS_EMBEDDING_MODEL=<deployment>` and the `AZURE_OPENAI_*` variables
(see [`.env.example`](.env.example)).

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Index size, model, retrieval mode, reranker and tracing status |
| `POST` | `/query` | `{"question": "...", "top_k": 4}` returns the answer, ranked sources and the Langfuse trace id |
| `POST` | `/query/stream` | Server-sent events: `sources`, then `token` events, then `done` (or `error`) |
| `POST` | `/ingest` | Rebuilds the index from `ESS_DATA_DIR`; requires `X-API-Key` when `ESS_API_KEY` is set |

```bash
curl -N -X POST localhost:8000/query/stream \
  -H 'content-type: application/json' \
  -d '{"question": "What is the notice period for grade G3?"}'
```

## Tracing with Langfuse

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` (Langfuse Cloud or
[self-hosted](https://langfuse.com/self-hosting)). Each request produces an `ess-query` trace with:

- `retrieve` (retriever): query, retrieval mode, candidate count and the final ranked sources
- `rerank` (span, nested): candidate count and top scores
- `generate` (generation): model, prompt messages, answer and time to first token

The trace id is returned in API responses, so a bad answer reported by a user can be found directly.
Without keys, tracing is a no-op.

## Evaluation

The golden set ([`eval/golden_set.jsonl`](eval/golden_set.jsonl)) has 32 questions over the sample corpus.
Each has a reference answer, the source document, and an `evidence` span: the exact sentence that answers
it. One question is deliberately out of scope to check that the assistant declines.

**Retrieval** (no LLM needed). A hit means a retrieved passage contains the evidence span:

```bash
python -m eval.retrieval_eval            # compares vector, bm25, hybrid, hybrid + rerank
```

**End to end with RAGAS** (faithfulness, answer relevancy, context precision, context recall), using
an OpenAI judge model:

```bash
pip install -e ".[eval]"
OPENAI_API_KEY=... python -m eval.ragas_eval --judge-model gpt-4o-mini
```

Results are written to `eval/results/`. No results are published here yet: they will be added from a run
on the default local stack (Llama 3.2 + nomic-embed-text), together with the settings used.

## Sample data

[`data/sample/`](data/sample/) contains HR policies for **Northwind Industries, a fictional company**,
written for this repository so the demo, tests and evaluation use shareable content. Point
`ESS_DATA_DIR` at your own folder of PDF, Markdown or text files to index real documents.

## Development

```bash
make dev     # install with all extras
make test    # offline tests with fake LLM and embedding providers
make lint
```

## Project layout

```
ess_assistant/
  api/            FastAPI app and schemas
  config.py       settings from ESS_* environment variables
  ingest.py       loaders and section-aware chunking
  retrieval.py    BM25, Chroma, reciprocal rank fusion, cross-encoder reranker
  pipeline.py     retrieve, prompt, generate, stream
  providers.py    Ollama / OpenAI / Azure OpenAI / fake providers
  tracing.py      optional Langfuse tracing
  cli.py          `ess ingest | ask | serve`
eval/             golden set, retrieval eval, RAGAS eval
tests/            pytest suite
legacy/           the original prototype scripts
```
