from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse
from urllib.request import Request, urlopen

from .store import SearchResult


DUCKDUCKGO_HTML_URL = "https://duckduckgo.com/html/?q={query}"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 RAG-WebSearch/1.0"


@dataclass(frozen=True)
class WebSearchHit:
    title: str
    url: str
    snippet: str


class WebSearchError(RuntimeError):
    """Raised when web search cannot complete."""


def search_web(query: str, limit: int = 4, timeout: float = 8.0) -> list[SearchResult]:
    cleaned = query.strip()
    if not cleaned or limit <= 0:
        return []

    url = DUCKDUCKGO_HTML_URL.format(query=quote_plus(cleaned))
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            html = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise WebSearchError(f"web search request failed: {exc}") from exc

    hits = _extract_duckduckgo_results(html)[:limit]
    results: list[SearchResult] = []
    for index, hit in enumerate(hits, start=1):
        text = "\n".join(
            item
            for item in (
                f"Title: {hit.title}",
                f"URL: {hit.url}",
                f"Snippet: {hit.snippet}" if hit.snippet else "",
            )
            if item
        )
        results.append(
            SearchResult(
                id=sha256(hit.url.encode("utf-8")).hexdigest(),
                doc_path=hit.url,
                chunk_index=index,
                text=text,
                score=round(max(0.35, 1.0 - (index - 1) * 0.08), 6),
            )
        )
    return results


def _extract_duckduckgo_results(html: str) -> list[WebSearchHit]:
    parser = _DuckDuckGoParser()
    parser.feed(html)
    parser.close()
    return parser.results


def _decode_duckduckgo_url(href: str) -> str:
    if not href:
        return ""
    absolute = urljoin("https://duckduckgo.com", unescape(href))
    parsed = urlparse(absolute)
    query = parse_qs(parsed.query)
    redirected = query.get("uddg", [""])[0]
    if redirected:
        return unquote(redirected)
    return absolute


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSearchHit] = []
        self._current_url = ""
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._in_title = False
        self._snippet_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = {key: value or "" for key, value in attrs}
        class_name = attrs_map.get("class", "")
        if tag == "a" and "result__a" in class_name:
            self._finish_current()
            self._current_url = _decode_duckduckgo_url(attrs_map.get("href", ""))
            self._title_parts = []
            self._snippet_parts = []
            self._in_title = True
            return
        if "result__snippet" in class_name:
            self._snippet_depth = 1
        elif self._snippet_depth:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if self._snippet_depth:
            self._snippet_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._snippet_depth:
            self._snippet_parts.append(data)

    def close(self) -> None:
        self._finish_current()
        super().close()

    def _finish_current(self) -> None:
        title = _clean_text(" ".join(self._title_parts))
        url = self._current_url.strip()
        snippet = _clean_text(" ".join(self._snippet_parts))
        if title and url and not _is_duckduckgo_internal(url):
            self.results.append(WebSearchHit(title=title, url=url, snippet=snippet))
        self._current_url = ""
        self._title_parts = []
        self._snippet_parts = []
        self._in_title = False
        self._snippet_depth = 0


def _clean_text(value: str) -> str:
    return " ".join(unescape(value).split())


def _is_duckduckgo_internal(url: str) -> bool:
    hostname = urlparse(url).hostname or ""
    return hostname.endswith("duckduckgo.com")
