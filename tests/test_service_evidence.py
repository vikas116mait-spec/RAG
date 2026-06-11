from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag.config import RagSettings
from rag.service import (
    ChatTurn,
    _add_insufficient_answer_suggestions,
    _answer_context_count,
    _cited_source_numbers,
    _compact_answer_evidence,
    _direct_chat_answer,
    _enrich_pdf_page_context,
    _retrieval_query,
)
from rag.store import SearchResult


class AnswerEvidenceTests(unittest.TestCase):
    def test_cited_sources_are_compacted_and_rebased(self) -> None:
        results = [
            _result("one"),
            _result("two"),
            _result("three"),
            _result("four"),
        ]

        answer, evidence = _compact_answer_evidence(
            "Direct answer [2].\n\nWhy this is supported\n- More detail [4].",
            results,
        )

        self.assertEqual(answer, "Direct answer [1].\n\nWhy this is supported\n- More detail [2].")
        self.assertEqual([item.id for _, item in evidence], ["two", "four"])
        self.assertEqual([citation for citation, _ in evidence], [1, 2])

    def test_insufficient_answers_return_no_sources(self) -> None:
        answer, evidence = _compact_answer_evidence(
            "I could not find enough supporting evidence in the indexed PDF to answer that correctly.",
            [_result("one")],
        )

        self.assertIn("could not find enough", answer or "")
        self.assertEqual(evidence, [])

    def test_insufficient_answers_include_question_suggestions(self) -> None:
        answer = _add_insufficient_answer_suggestions(
            "I could not find enough supporting evidence in the indexed PDF to answer that correctly.",
            [
                SearchResult(
                    id="chunk",
                    doc_path="AttentionIsAllYouNeed.pdf#page_index=2#page=3",
                    chunk_index=0,
                    text="Multi-Head Attention\nScaled dot-product attention is described in this section.",
                    score=0.7,
                )
            ],
        )

        self.assertIn("Try asking:", answer or "")
        self.assertIn("Summarize AttentionIsAllYouNeed.pdf.", answer or "")
        self.assertIn("What are the key points on page 3?", answer or "")
        self.assertIn("What does the PDF say about Multi-Head Attention?", answer or "")

    def test_greeting_gets_direct_helpful_answer(self) -> None:
        answer = _direct_chat_answer("hi")

        self.assertIn("ready to help", answer or "")
        self.assertIn("Try asking:", answer or "")
        self.assertIn("Summarize the indexed PDF.", answer or "")

    def test_greeting_mentions_web_when_enabled(self) -> None:
        answer = _direct_chat_answer("hi", web_search=True)

        self.assertIn("web search", answer or "")

    def test_capability_prompt_gets_suggestions(self) -> None:
        answer = _direct_chat_answer("what can you do?")

        self.assertIn("answer questions from the indexed PDF", answer or "")
        self.assertIn("What are the main topics covered in the PDF?", answer or "")

    def test_thanks_gets_direct_answer(self) -> None:
        answer = _direct_chat_answer("thank you")

        self.assertIn("You're welcome", answer or "")
        self.assertIn("Try asking:", answer or "")

    def test_pdf_question_still_uses_retrieval_path(self) -> None:
        self.assertIsNone(_direct_chat_answer("Explain multi-head attention from the PDF."))

    def test_citation_parser_dedupes_in_answer_order(self) -> None:
        self.assertEqual(_cited_source_numbers("A [3, 1]. B [3].", source_count=4), [3, 1])

    def test_follow_up_query_uses_previous_user_turn(self) -> None:
        query = _retrieval_query(
            "What about memory?",
            [
                ChatTurn(role="user", content="Explain LoRA in fine-tuning."),
                ChatTurn(role="assistant", content="LoRA reduces trainable parameters."),
            ],
        )

        self.assertIn("Explain LoRA", query)
        self.assertIn("What about memory?", query)

    def test_standalone_query_does_not_absorb_history(self) -> None:
        query = _retrieval_query(
            "Who are the authors of the report?",
            [ChatTurn(role="user", content="Explain LoRA in fine-tuning.")],
        )

        self.assertEqual(query, "Who are the authors of the report?")

    def test_sequence_questions_get_more_internal_context(self) -> None:
        self.assertGreaterEqual(
            _answer_context_count(6, "Explain all seven stages and steps involved"),
            8,
        )

    def test_pdf_page_context_uses_full_extracted_page_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            upload_dir = Path(tmpdir)
            extracted_dir = upload_dir / "extracted"
            extracted_dir.mkdir()
            payload = {
                "pages": [
                    {
                        "page_index": 4,
                        "page_number": 5,
                        "text": "Full extracted page text with Stage 3 and all of its steps.",
                    }
                ]
            }
            (extracted_dir / "abc-document.json").write_text(json.dumps(payload), encoding="utf-8")

            results = [
                SearchResult(
                    id="chunk",
                    doc_path="abc-document.pdf#page_index=4#page=5",
                    chunk_index=0,
                    text="Short chunk",
                    score=0.7,
                )
            ]

            enriched = _enrich_pdf_page_context(results, RagSettings(upload_dir=str(upload_dir)))

        self.assertEqual(enriched[0].text, "Full extracted page text with Stage 3 and all of its steps.")

    def test_sequence_pdf_context_includes_next_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            upload_dir = Path(tmpdir)
            extracted_dir = upload_dir / "extracted"
            extracted_dir.mkdir()
            payload = {
                "pages": [
                    {"page_index": 10, "page_number": 11, "text": "Stage page begins."},
                    {"page_index": 11, "page_number": 12, "text": "Continuation page has remaining steps."},
                ]
            }
            (extracted_dir / "abc-document.json").write_text(json.dumps(payload), encoding="utf-8")
            results = [
                SearchResult(
                    id="chunk",
                    doc_path="abc-document.pdf#page_index=10#page=11",
                    chunk_index=0,
                    text="Stage page begins.",
                    score=0.7,
                )
            ]

            enriched = _enrich_pdf_page_context(
                results,
                RagSettings(upload_dir=str(upload_dir)),
                include_next_page=True,
            )

        self.assertIn("Stage page begins.", enriched[0].text)
        self.assertIn("Continuation page has remaining steps.", enriched[0].text)


def _result(identifier: str) -> SearchResult:
    return SearchResult(
        id=identifier,
        doc_path=f"{identifier}.pdf#page_index=0#page=1",
        chunk_index=0,
        text=f"{identifier} text",
        score=0.5,
    )


if __name__ == "__main__":
    unittest.main()
