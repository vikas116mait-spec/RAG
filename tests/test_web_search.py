from __future__ import annotations

import unittest

from rag.web_search import _extract_duckduckgo_results


class WebSearchTests(unittest.TestCase):
    def test_extracts_duckduckgo_html_results(self) -> None:
        html = """
        <div class="result">
          <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fpaper">Example Paper</a>
          <a class="result__snippet">A useful snippet about the paper.</a>
        </div>
        <div class="result">
          <a class="result__a" href="https://example.org/docs">Docs Page</a>
          <div class="result__snippet">Reference documentation snippet.</div>
        </div>
        """

        results = _extract_duckduckgo_results(html)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].title, "Example Paper")
        self.assertEqual(results[0].url, "https://example.com/paper")
        self.assertEqual(results[0].snippet, "A useful snippet about the paper.")
        self.assertEqual(results[1].title, "Docs Page")


if __name__ == "__main__":
    unittest.main()
