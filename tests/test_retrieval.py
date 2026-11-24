import pytest

from ess_assistant.retrieval import reciprocal_rank_fusion, tokenize


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert list(fused)[:2] in (["a", "b"], ["b", "a"])
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["d"] < fused["c"] or fused["d"] == pytest.approx(fused["c"])


def test_rrf_single_list_preserves_order():
    assert list(reciprocal_rank_fusion([["x", "y", "z"]])) == ["x", "y", "z"]


def test_tokenize_drops_stopwords():
    assert tokenize("How many casual leaves do I get?") == ["many", "casual", "leaves", "get"]


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_modes_return_ranked_results(pipeline, mode):
    pipeline.retriever.mode = mode
    results = pipeline.retrieve("How many days of casual leave per year?", top_k=3)
    assert 0 < len(results) <= 3
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_hybrid_finds_keyword_heavy_answer(pipeline):
    results = pipeline.retrieve("festival advance instalments", top_k=3)
    assert any("Festival advance" in r.chunk.text for r in results)
    assert "rrf" in results[0].scores


class _ReverseReranker:
    def rerank(self, query, candidates):
        for i, c in enumerate(reversed(candidates)):
            c.score = float(len(candidates) - i)
        return sorted(candidates, key=lambda c: c.score, reverse=True)


def test_reranker_reorders_candidates(pipeline):
    before = [r.chunk.id for r in pipeline.retrieve("sick leave certificate", top_k=20)]
    pipeline.retriever.reranker = _ReverseReranker()
    after = [r.chunk.id for r in pipeline.retrieve("sick leave certificate", top_k=20)]
    assert after == list(reversed(before))
