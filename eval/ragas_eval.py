"""End-to-end RAGAS evaluation on the golden set.

Generates an answer for each golden question with the configured pipeline, then scores it with
RAGAS using a judge LLM (OpenAI by default; needs OPENAI_API_KEY). Install with ``pip install '.[eval]'``.

    python -m eval.ragas_eval --judge-model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ess_assistant.config import get_settings
from ess_assistant.pipeline import RAGPipeline

from .common import RESULTS, load_golden


def run_pipeline(golden: list[dict]) -> list[dict]:
    settings = get_settings()
    pipeline = RAGPipeline(settings)
    if not pipeline.ready:
        pipeline.index()
    rows = []
    for g in golden:
        start = time.perf_counter()
        ans = pipeline.answer(g["question"])
        rows.append(
            {
                "user_input": g["question"],
                "response": ans.answer,
                "retrieved_contexts": [c.chunk.text for c in ans.contexts],
                "reference": g["ground_truth"],
                "latency_s": round(time.perf_counter() - start, 2),
            }
        )
        print(f"[{len(rows)}/{len(golden)}] {g['question']}")
    return rows


def score(rows: list[dict], judge_model: str) -> dict:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    dataset = EvaluationDataset.from_list(
        [{k: r[k] for k in ("user_input", "response", "retrieved_contexts", "reference")} for r in rows]
    )
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=LangchainLLMWrapper(ChatOpenAI(model=judge_model, temperature=0)),
        embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings()),
    )
    df = result.to_pandas()
    metrics = [
        c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")
    ]
    return {
        "summary": {m: round(float(df[m].mean()), 3) for m in metrics},
        "per_question": df.to_dict("records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default="gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=RESULTS / "ragas.json")
    args = ap.parse_args()

    s = get_settings()
    golden = load_golden()[: args.limit]
    rows = run_pipeline(golden)
    scores = score(rows, args.judge_model)
    latencies = sorted(r["latency_s"] for r in rows)
    scores["summary"]["p50_latency_s"] = latencies[len(latencies) // 2]
    scores["settings"] = {
        "llm": f"{s.llm_provider}:{s.llm_model}",
        "embedding": f"{s.embedding_provider}:{s.embedding_model}",
        "retrieval_mode": s.retrieval_mode,
        "reranker": s.reranker,
        "judge": args.judge_model,
        "questions": len(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2, default=str))
    print(json.dumps(scores["summary"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
