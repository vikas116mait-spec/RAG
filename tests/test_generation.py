from __future__ import annotations

import unittest
from unittest.mock import patch

from rag.generation import (
    GenerationTimeoutError,
    _format_context,
    _insufficient_context_message,
    _rag_instructions,
    _request_json,
    _sanitize_answer,
    generate_answer,
)
from rag.store import SearchResult


class GenerationContextTests(unittest.TestCase):
    def test_context_includes_page_labels_and_relevance(self) -> None:
        context = _format_context(
            [
                SearchResult(
                    id="a",
                    doc_path="LLM_fine_tuning.pdf#page_index=14#page=15",
                    chunk_index=2,
                    text="Fine tuning adapts a pretrained model to a target task.",
                    score=0.812345,
                )
            ]
        )

        self.assertIn("[1] LLM_fine_tuning.pdf, page 15, PageIndex 14", context)
        self.assertIn("chunk 2", context)
        self.assertIn("relevance 0.812", context)
        self.assertIn("Fine tuning adapts", context)

    def test_empty_context_is_explicit(self) -> None:
        self.assertEqual(_format_context([]), "No relevant context was retrieved.")

    def test_invalid_citations_are_removed(self) -> None:
        text = _sanitize_answer("Supported fact [1]. Invented citation [9]. Mixed [1, 3].", source_count=2)

        self.assertEqual(text, "Supported fact [1]. Invented citation. Mixed [1].")

    def test_empty_answer_uses_insufficient_context_message(self) -> None:
        self.assertEqual(_sanitize_answer("", source_count=2), _insufficient_context_message())

    def test_trailing_reference_dump_is_removed(self) -> None:
        text = _sanitize_answer(
            "Answer\nThis is supported [1].\n\nSources:\n[1] long raw source\n[2] another source",
            source_count=2,
        )

        self.assertEqual(text, "Answer\nThis is supported [1].")

    def test_latex_math_delimiters_are_removed(self) -> None:
        text = _sanitize_answer(
            "The encoder uses $N=6$ layers and $$d_{model}=512$$ dimensions [1].",
            source_count=1,
        )

        self.assertEqual(text, "The encoder uses N=6 layers and d_model=512 dimensions [1].")

    def test_latex_formula_is_made_plain_text(self) -> None:
        text = _sanitize_answer(
            r"The formula is $Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$ [1].",
            source_count=1,
        )

        self.assertEqual(
            text,
            "The formula is Attention(Q, K, V) = softmax((QK^T) / (sqrt(d_k)))V [1].",
        )

    def test_llm_model_question_lists_exact_models_from_model_section(self) -> None:
        answer = generate_answer(
            "what are llm models",
            [
                SearchResult(
                    id="intro",
                    doc_path="paper.pdf#page_index=1#page=2",
                    chunk_index=1,
                    text="Large language models have rapidly developed and are used in patent tasks.",
                    score=0.9,
                ),
                SearchResult(
                    id="models",
                    doc_path="paper.pdf#page_index=3#page=4",
                    chunk_index=2,
                    text=(
                        "4.1 Models Because the proposed task is long document classification task, "
                        "The chosen models are: Long-\nformer, Llama2, Llama3, GPT-4o to assess them. "
                        "Longformer is a Encoder-only model. Llama2, Llama3 are decoder-only models. "
                        "We used Llama2 7B, 13B and Llama3 8B, 70B."
                    ),
                    score=0.8,
                ),
            ],
        )

        self.assertIsNotNone(answer)
        self.assertEqual(answer.provider, "retrieval-rule")
        self.assertIn("Longformer, Llama2, Llama3, and GPT-4o [2]", answer.text)
        self.assertIn("Llama2 7B and 13B, and Llama3 8B and 70B [2]", answer.text)

    def test_prompt_uses_notebook_style_limited_evidence(self) -> None:
        instructions = _rag_instructions()

        self.assertIn("NotebookLM-style", instructions)
        self.assertIn("at most 3 citations", instructions)
        self.assertIn("Why this is supported", instructions)
        self.assertIn("Do not include a References or Sources list", instructions)
        self.assertIn("Write math in plain text without LaTeX delimiters", instructions)
        self.assertIn("copy the exact answer span", instructions)
        self.assertIn("list the exact model names", instructions)

    def test_thinking_prompt_adds_checked_summary_without_private_reasoning(self) -> None:
        instructions = _rag_instructions(thinking=True)

        self.assertIn("How I checked", instructions)
        self.assertIn("Do not reveal private chain-of-thought", instructions)

    def test_web_search_prompt_mentions_web_evidence(self) -> None:
        instructions = _rag_instructions(web_search=True)

        self.assertIn("web search snippets", instructions)
        self.assertIn("indexed PDF or web results", _insufficient_context_message(web_search=True))

    def test_llm_timeout_is_reported_cleanly(self) -> None:
        with patch("rag.generation.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(GenerationTimeoutError) as context:
                _request_json(
                    "http://llm.local/api/chat",
                    method="POST",
                    payload={"model": "slow"},
                    api_key="",
                    timeout=1,
                )

        self.assertIn("timed out after 1s", str(context.exception))


if __name__ == "__main__":
    unittest.main()
