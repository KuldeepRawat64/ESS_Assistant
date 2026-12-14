"""Retrieval-only evaluation: hit rate and MRR per retrieval mode.

A retrieved chunk counts as relevant when it contains the golden item's ``evidence`` text, the exact
sentence that answers the question, so this measures passage-level retrieval, not just the right file.

No LLM is needed, so this runs quickly and cheaply. Example:

    ESS_EMBEDDING_PROVIDER=ollama ESS_EMBEDDING_MODEL=nomic-embed-text python -m eval.retrieval_eval
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from ess_assistant.config import get_settings
from ess_assistant.pipeline import RAGPipeline
from ess_assistant.retrieval import CrossEncoderReranker

from .common import RESULTS, load_golden

CONFIGS = [
    ("vector", False),
    ("bm25", False),
    ("hybrid", False),
    ("hybrid", True),
]


def first_relevant_rank(texts: list[str], evidence: str) -> int | None:
    for rank, text in enumerate(texts, start=1):
        if evidence in text:
            return rank
    return None


def evaluate(pipeline: RAGPipeline, golden: list[dict], k: int) -> dict:
    items = [g for g in golden if g.get("evidence")]
    ranks = []
    for g in items:
        texts = [c.chunk.text for c in pipeline.retrieve(g["question"], top_k=k)]
        ranks.append(first_relevant_rank(texts, g["evidence"]))
    n = len(items)
    return {
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
        f"mrr@{k}": round(sum(1 / r for r in ranks if r) / n, 3),
        "n": n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--out", type=Path, default=RESULTS / "retrieval.json")
    args = ap.parse_args()

    base = get_settings().model_copy(update={"llm_provider": "fake", "reranker": "none"})
    golden = load_golden()
    reranker = None
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = RAGPipeline(base.model_copy(update={"index_dir": Path(tmp)}))
        pipeline.index()
        for mode, rerank in CONFIGS:
            if rerank and reranker is None:
                reranker = CrossEncoderReranker(base.reranker_model)
            pipeline.retriever.mode = mode
            pipeline.retriever.reranker = reranker if rerank else None
            name = mode + (" + rerank" if rerank else "")
            row = {"config": name, **evaluate(pipeline, golden, args.k)}
            rows.append(row)
            print(json.dumps(row))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "embedding": f"{base.embedding_provider}:{base.embedding_model}",
        "reranker_model": base.reranker_model,
        "chunk_size": base.chunk_size,
        "k": args.k,
    }
    args.out.write_text(json.dumps({"settings": meta, "results": rows}, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
