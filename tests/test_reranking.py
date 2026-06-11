from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from rag.reranking import _blend_scores, _late_interaction_score, rerank_search_results
from rag.store import SearchResult


class RerankingTests(unittest.TestCase):
    def test_late_interaction_maxsim_prefers_matching_passage_tokens(self) -> None:
        query = [[1.0, 0.0], [0.0, 1.0]]
        matching_passage = [[1.0, 0.0], [0.0, 1.0]]
        weak_passage = [[1.0, 0.0], [1.0, 0.0]]

        self.assertGreater(
            _late_interaction_score(query, matching_passage),
            _late_interaction_score(query, weak_passage),
        )

    def test_blended_scores_can_outweigh_base_hybrid_rank(self) -> None:
        scores = _blend_scores(
            base_scores=[0.99, 0.2],
            rerank_scores=[0.1, 0.95],
            rerank_weight=0.82,
        )

        self.assertGreater(scores[1], scores[0])

    def test_rerank_disabled_returns_existing_order(self) -> None:
        results = [
            SearchResult(id="a", doc_path="a.pdf", chunk_index=0, text="A", score=0.9),
            SearchResult(id="b", doc_path="b.pdf", chunk_index=0, text="B", score=0.1),
        ]
        with patch.dict(os.environ, {"RAG_RERANK_PROVIDER": "none"}):
            reranked = rerank_search_results("question", results, top_k=1)

        self.assertEqual([result.id for result in reranked], ["a"])

    def test_broad_and_metadata_queries_skip_late_rerank(self) -> None:
        results = [
            SearchResult(id="first", doc_path="paper.pdf#page_index=0#page=1", chunk_index=0, text="Title", score=0.2),
            SearchResult(id="second", doc_path="paper.pdf#page_index=1#page=2", chunk_index=0, text="Abstract", score=0.1),
        ]
        with patch.dict(os.environ, {"RAG_RERANK_PROVIDER": "late-interaction"}):
            summary = rerank_search_results("Summarize this PDF", results, top_k=1)
            metadata = rerank_search_results("Who are the authors?", results, top_k=1)

        self.assertEqual([result.id for result in summary], ["first"])
        self.assertEqual([result.id for result in metadata], ["first"])


if __name__ == "__main__":
    unittest.main()
