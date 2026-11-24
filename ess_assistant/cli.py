"""Command line entry point: ``ess ingest``, ``ess ask "question"``, ``ess serve``."""

from __future__ import annotations

import argparse
import sys

from .config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ess", description="ESS Assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="(Re)build the index from ESS_DATA_DIR")
    ask = sub.add_parser("ask", help="Ask a question and stream the answer")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=None)
    serve = sub.add_parser("serve", help="Run the API server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("ess_assistant.api.main:app", host=args.host, port=args.port)
        return 0

    from .pipeline import RAGPipeline
    from .tracing import tracer

    pipeline = RAGPipeline(get_settings())
    if args.cmd == "ingest":
        stats = pipeline.index()
        print(f"Indexed {stats.chunks} chunks from {stats.documents} documents in {stats.seconds}s")
    else:
        if not pipeline.ready:
            pipeline.index()
        result = pipeline.stream(args.question, args.top_k)
        for token in result.tokens:
            sys.stdout.write(token)
            sys.stdout.flush()
        print("\n\nSources:")
        for i, c in enumerate(result.contexts, start=1):
            print(f"  [{i}] {c.chunk.source} > {c.chunk.section} (score {c.score:.3f})")
    tracer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
