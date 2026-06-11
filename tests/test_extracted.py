from __future__ import annotations

import unittest

from rag.chunking import Chunk
from rag.extracted import build_extracted_payload, render_extracted_html
from rag.pdf_ingest import PdfPage, normalize_extracted_text, source_id


class ExtractedPayloadTests(unittest.TestCase):
    def test_pdf_text_normalization_cleans_ligatures_and_hyphenation(self) -> None:
        text = normalize_extracted_text(
            "The chosen models are: Long-\n"
            "former and classiﬁcation models.\n"
            "They handle docu-\n"
            "ment inputs."
        )

        self.assertEqual(
            text,
            "The chosen models are: Longformer and classification models. They handle document inputs.",
        )

    def test_payload_groups_chunks_by_pdf_page(self) -> None:
        pages = [
            PdfPage(page_index=0, page_number=1, text="Title page text"),
            PdfPage(page_index=1, page_number=2, text="Second page text"),
        ]
        chunks = [
            Chunk(doc_path=source_id("demo.pdf", 0, 1), chunk_index=0, text="Title chunk"),
            Chunk(doc_path=source_id("demo.pdf", 1, 2), chunk_index=0, text="Second chunk"),
        ]

        payload = build_extracted_payload(
            filename="demo.pdf",
            saved_path="uploads/demo.pdf",
            database="rag",
            collection="rag_chunking",
            pages=pages,
            chunks=chunks,
            indexed_chunks=2,
            chunk_size=1200,
            overlap=180,
            use_ocr=False,
        )

        self.assertEqual(payload["page_count"], 2)
        self.assertEqual(payload["pages"][0]["chunks"][0]["text"], "Title chunk")
        self.assertEqual(payload["pages"][1]["chunks"][0]["text"], "Second chunk")

    def test_extracted_html_escapes_pdf_text(self) -> None:
        payload = build_extracted_payload(
            filename="<demo>.pdf",
            saved_path="uploads/demo.pdf",
            database="rag",
            collection="rag_chunking",
            pages=[PdfPage(page_index=0, page_number=1, text="<script>alert(1)</script>")],
            chunks=[
                Chunk(
                    doc_path=source_id("<demo>.pdf", 0, 1),
                    chunk_index=0,
                    text="<b>chunk</b>",
                )
            ],
            indexed_chunks=1,
            chunk_size=1200,
            overlap=180,
            use_ocr=False,
        )

        html = render_extracted_html(payload)

        self.assertIn("&lt;demo&gt;.pdf", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertIn("&lt;b&gt;chunk&lt;/b&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)


if __name__ == "__main__":
    unittest.main()
