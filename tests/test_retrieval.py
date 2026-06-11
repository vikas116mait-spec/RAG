from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.chunking import Chunk
from rag.retrieval import (
    hybrid_rerank,
    is_broad_query,
    is_metadata_query,
    is_sequence_query,
    meaningful_tokens,
    select_answer_context,
)
from rag.store import SearchResult, VectorStore


class HybridRetrievalTests(unittest.TestCase):
    def test_lexical_evidence_beats_wrong_high_vector_score(self) -> None:
        candidates = [
            SearchResult(
                id="wrong",
                doc_path="manual.pdf#page_index=10#page=11",
                chunk_index=0,
                text="Bananas and oranges are shipped in wooden boxes.",
                score=0.99,
            ),
            SearchResult(
                id="right",
                doc_path="policy.pdf#page_index=1#page=2",
                chunk_index=0,
                text="The cancellation fee is 25 dollars after the grace period.",
                score=0.05,
            ),
        ]

        results = hybrid_rerank("What is the cancellation fee?", candidates, top_k=1)

        self.assertEqual(results[0].id, "right")
        self.assertGreater(results[0].score, 0.5)

    def test_broad_pdf_questions_prefer_early_document_context(self) -> None:
        candidates = [
            SearchResult(
                id="later",
                doc_path="paper.pdf#page_index=52#page=53",
                chunk_index=0,
                text="A detailed appendix lists optimizer hyperparameters.",
                score=0.2,
            ),
            SearchResult(
                id="first",
                doc_path="paper.pdf#page_index=0#page=1",
                chunk_index=0,
                text="This paper introduces large language model fine tuning and adapter methods.",
                score=0.2,
            ),
        ]

        results = hybrid_rerank("Summarize this PDF", candidates, top_k=1)

        self.assertEqual(results[0].id, "first")
        self.assertGreater(results[0].score, 0.9)

    def test_summary_instruction_words_do_not_drive_retrieval(self) -> None:
        candidates = [
            SearchResult(
                id="random",
                doc_path="paper.pdf#page_index=53#page=54",
                chunk_index=0,
                text="The appendix has three bullet points about rejected training samples.",
                score=0.2,
            ),
            SearchResult(
                id="abstract",
                doc_path="paper.pdf#page_index=1#page=2",
                chunk_index=0,
                text="Abstract. This report examines fine tuning large language models.",
                score=0.2,
            ),
        ]

        results = hybrid_rerank("Summarize the indexed PDF in three bullet points.", candidates, top_k=1)

        self.assertEqual(results[0].id, "abstract")

    def test_metadata_questions_prefer_title_page(self) -> None:
        candidates = [
            SearchResult(
                id="body",
                doc_path="paper.pdf#page_index=14#page=15",
                chunk_index=0,
                text="The report outlines objectives and structure for practitioners.",
                score=0.95,
            ),
            SearchResult(
                id="title",
                doc_path="paper.pdf#page_index=0#page=1",
                chunk_index=0,
                text="The Ultimate Guide to Fine-Tuning LLMs. Venkatesh Balavadhani Parthasarathy, Ahtsham Zafar, Aafaq Khan, and Arsalan Shahid.",
                score=0.05,
            ),
        ]

        results = hybrid_rerank("Who are the authors of the report?", candidates, top_k=1)

        self.assertEqual(results[0].id, "title")

    def test_token_normalization_keeps_query_terms_useful(self) -> None:
        self.assertIn("adapter", meaningful_tokens("adapters"))
        self.assertTrue(is_broad_query("What topic is discussed in this PDF?"))
        self.assertTrue(is_metadata_query("Who are the authors?"))

    def test_answer_context_filters_unsupported_specific_questions(self) -> None:
        candidates = [
            SearchResult(
                id="unrelated",
                doc_path="paper.pdf#page_index=1#page=2",
                chunk_index=0,
                text="This abstract explains large language model fine tuning.",
                score=0.24,
            )
        ]

        selected = select_answer_context("What is the refund deadline?", candidates, max_results=4)

        self.assertEqual(selected, [])

    def test_answer_context_keeps_direct_evidence(self) -> None:
        candidates = [
            SearchResult(
                id="right",
                doc_path="policy.pdf#page_index=3#page=4",
                chunk_index=0,
                text="Refund requests are accepted within 30 days of purchase.",
                score=0.8,
            ),
            SearchResult(
                id="weak",
                doc_path="guide.pdf#page_index=0#page=1",
                chunk_index=0,
                text="The installation guide explains setup.",
                score=0.2,
            ),
        ]

        selected = select_answer_context("What is the refund deadline?", candidates, max_results=4)

        self.assertEqual([result.id for result in selected], ["right"])

    def test_metadata_answer_context_keeps_title_page_without_author_word(self) -> None:
        candidates = [
            SearchResult(
                id="title",
                doc_path="paper.pdf#page_index=0#page=1",
                chunk_index=0,
                text="The Ultimate Guide. Venkatesh, Ahtsham, Aafaq, and Arsalan.",
                score=0.4,
            )
        ]

        selected = select_answer_context("Who are the authors of the report?", candidates, max_results=4)

        self.assertEqual([result.id for result in selected], ["title"])

    def test_sequence_questions_keep_each_stage_in_order(self) -> None:
        candidates = [
            SearchResult(
                id="toc",
                doc_path="paper.pdf#page_index=2#page=3",
                chunk_index=0,
                text=(
                    "2.1 Stage 1: Dataset Preparation . . . 14\n"
                    "2.2 Stage 2: Model Initialisation . . . 14\n"
                    "2.3 Stage 3: Training Environment Setup . . . 14\n"
                    "2.4 Stage 4: Fine-Tuning . . . 15\n"
                    "2.5 Stage 5: Evaluation . . . 15\n"
                    "2.6 Stage 6: Deployment . . . 16\n"
                    "2.7 Stage 7: Monitoring . . . 16"
                ),
                score=0.99,
            ),
            SearchResult(
                id="stage7",
                doc_path="paper.pdf#page_index=72#page=73",
                chunk_index=0,
                text="Chapter 9\nStage 7: Monitoring and Maintenance\n9.1 Steps Involved in Monitoring.",
                score=0.7,
            ),
            SearchResult(
                id="stage3",
                doc_path="paper.pdf#page_index=26#page=27",
                chunk_index=0,
                text="Chapter 5\nStage 3: Training Setup\n5.1 Steps Involved in Training Setup.",
                score=0.4,
            ),
            SearchResult(
                id="stage4",
                doc_path="paper.pdf#page_index=34#page=35",
                chunk_index=0,
                text="Chapter 6\nStage 4: Fine-Tuning\n6.1 Steps Involved in Fine-Tuning.",
                score=0.35,
            ),
            SearchResult(
                id="stage5",
                doc_path="paper.pdf#page_index=56#page=57",
                chunk_index=0,
                text="Chapter 7\nStage 5: Evaluation and Validation\n7.1 Steps Involved in Evaluating.",
                score=0.34,
            ),
            SearchResult(
                id="stage6",
                doc_path="paper.pdf#page_index=64#page=65",
                chunk_index=0,
                text="Chapter 8\nStage 6: Deployment\n8.1 Steps Involved in Deploying.",
                score=0.33,
            ),
            SearchResult(
                id="stage1",
                doc_path="paper.pdf#page_index=16#page=17",
                chunk_index=0,
                text="Chapter 3\nStage 1: Data Preparation\n3.1 Steps Involved in Data Preparation.",
                score=0.3,
            ),
            SearchResult(
                id="stage2",
                doc_path="paper.pdf#page_index=21#page=22",
                chunk_index=0,
                text="Chapter 4\nStage 2: Model Initialisation\n4.1 Steps Involved in Model Initialisation.",
                score=0.2,
            ),
        ]

        selected = select_answer_context(
            "Explain all seven stages and the steps involved in each stage",
            candidates,
            max_results=8,
        )

        self.assertTrue(is_sequence_query("Explain all seven stages and the steps involved in each stage"))
        self.assertEqual(
            [result.id for result in selected],
            ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7"],
        )
        self.assertNotIn("toc", [result.id for result in selected])


class VectorStoreRetrievalTests(unittest.TestCase):
    def test_sqlite_store_returns_exact_policy_chunk_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(Path(tmpdir) / "index.sqlite3")
            try:
                store.add_chunks(
                    [
                        Chunk(
                            doc_path="guide.pdf#page_index=0#page=1",
                            chunk_index=0,
                            text="The installation guide explains setup and command line usage.",
                        ),
                        Chunk(
                            doc_path="policy.pdf#page_index=4#page=5",
                            chunk_index=0,
                            text="Refund requests are accepted within 30 days of purchase.",
                        ),
                        Chunk(
                            doc_path="notes.pdf#page_index=2#page=3",
                            chunk_index=0,
                            text="The quarterly roadmap covers dashboard refresh work.",
                        ),
                    ]
                )

                results = store.search("How many days do I have for a refund?", top_k=1)
            finally:
                store.close()

        self.assertEqual(results[0].doc_path, "policy.pdf#page_index=4#page=5")


if __name__ == "__main__":
    unittest.main()
