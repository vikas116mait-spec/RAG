from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .store import SearchResult


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
PAGE_RE = re.compile(r"#page=(\d+)")
PAGE_INDEX_RE = re.compile(r"#page_index=(\d+)")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "brief",
    "briefly",
    "bullet",
    "bullets",
    "by",
    "can",
    "concise",
    "could",
    "did",
    "do",
    "does",
    "five",
    "four",
    "for",
    "from",
    "give",
    "how",
    "i",
    "index",
    "indexed",
    "in",
    "is",
    "it",
    "list",
    "main",
    "me",
    "of",
    "on",
    "one",
    "or",
    "pdf",
    "please",
    "point",
    "points",
    "report",
    "show",
    "summarize",
    "tell",
    "that",
    "the",
    "three",
    "this",
    "to",
    "two",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

METADATA_QUERY_TERMS = {
    "author",
    "authors",
    "date",
    "title",
    "wrote",
}

BROAD_QUERY_TERMS = {
    "about",
    "abstract",
    "author",
    "authors",
    "date",
    "document",
    "intro",
    "introduction",
    "key",
    "overview",
    "point",
    "points",
    "summary",
    "summarise",
    "summarize",
    "title",
    "topic",
    "topics",
    "wrote",
}

MIN_ANSWER_TERM_COVERAGE = 0.34
MIN_ANSWER_SCORE_WITHOUT_COVERAGE = 0.52
SEQUENCE_QUERY_TERMS = {
    "all",
    "complete",
    "each",
    "entire",
    "every",
    "pipeline",
    "phase",
    "phases",
    "process",
    "seven",
    "stage",
    "stages",
    "step",
    "steps",
    "workflow",
}
DETAIL_QUERY_TERMS = {
    "describe",
    "detail",
    "detailed",
    "each",
    "explain",
    "involved",
    "step",
    "steps",
}
STAGE_RE = re.compile(r"\bstage\s+(\d{1,2})\b", re.IGNORECASE)


def hybrid_rerank(query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
    """Rerank vector candidates with lexical evidence and document-position signals."""
    if top_k <= 0 or not candidates:
        return []

    deduped = _dedupe_candidates(candidates)
    query_terms = meaningful_tokens(query)
    broad_query = is_broad_query(query)
    if is_metadata_query(query):
        metadata_ranked = [
            replace(result, score=round(_overview_score(result.doc_path), 6))
            for result in deduped
        ]
        return sorted(
            metadata_ranked,
            key=lambda result: (_overview_score(result.doc_path), result.score),
            reverse=True,
        )[:top_k]
    if not query_terms:
        if broad_query:
            overview_ranked = [
                replace(result, score=round(_overview_score(result.doc_path), 6))
                for result in deduped
            ]
            return sorted(
                overview_ranked,
                key=lambda result: (_overview_score(result.doc_path), result.score),
                reverse=True,
            )[:top_k]
        return sorted(deduped, key=lambda result: result.score, reverse=True)[:top_k]

    bm25_scores = _bm25_scores(query_terms, deduped)
    vector_scores = _normalize_scores([result.score for result in deduped])
    lexical_scores = _normalize_scores(bm25_scores)
    phrase_scores = [_phrase_score(query, result.text) for result in deduped]
    source_scores = [_source_score(query_terms, result.doc_path) for result in deduped]
    overview_scores = [_overview_score(result.doc_path) for result in deduped]

    reranked: list[SearchResult] = []
    for index, result in enumerate(deduped):
        score = (
            0.24 * vector_scores[index]
            + 0.58 * lexical_scores[index]
            + 0.10 * phrase_scores[index]
            + 0.04 * source_scores[index]
        )
        if broad_query:
            score += 0.22 * overview_scores[index]
        reranked.append(replace(result, score=round(score, 6)))

    reranked.sort(key=lambda result: (result.score, -_source_position(result.doc_path)), reverse=True)
    return reranked[:top_k]


def meaningful_tokens(text: str) -> list[str]:
    tokens = [_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(text.lower())]
    return [token for token in tokens if token and token not in STOPWORDS]


def select_answer_context(
    query: str,
    results: list[SearchResult],
    max_results: int,
) -> list[SearchResult]:
    """Keep only chunks that are safe to use as answer evidence."""
    if max_results <= 0 or not results:
        return []

    deduped = _dedupe_candidates(results)
    if is_sequence_query(query):
        sequence_context = _select_sequence_context(query, deduped, max_results)
        if sequence_context:
            return sequence_context

    if is_metadata_query(query):
        return deduped[:max_results]
    if is_broad_query(query):
        return deduped[:max_results]

    query_terms = set(meaningful_tokens(query))
    if not query_terms:
        return deduped[:max_results]

    scored = [
        (result, answer_term_coverage(query_terms, result), result.score)
        for result in deduped
    ]
    best_coverage = max((coverage for _, coverage, _ in scored), default=0.0)
    if best_coverage < MIN_ANSWER_TERM_COVERAGE:
        return []

    selected: list[SearchResult] = []
    for result, coverage, score in scored:
        if coverage > 0 or score >= MIN_ANSWER_SCORE_WITHOUT_COVERAGE:
            selected.append(result)
        if len(selected) >= max_results:
            break
    return selected


def answer_term_coverage(query_terms: set[str], result: SearchResult) -> float:
    if not query_terms:
        return 0.0
    evidence_terms = set(meaningful_tokens(f"{result.doc_path} {result.text}"))
    if not evidence_terms:
        return 0.0
    return len(query_terms & evidence_terms) / len(query_terms)


def is_broad_query(query: str) -> bool:
    raw_tokens = {_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(query.lower())}
    if raw_tokens & BROAD_QUERY_TERMS:
        return True
    return False


def is_metadata_query(query: str) -> bool:
    raw_tokens = {_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(query.lower())}
    return bool(raw_tokens & METADATA_QUERY_TERMS)


def is_sequence_query(query: str) -> bool:
    normalized = {_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(query.lower())}
    if not normalized & SEQUENCE_QUERY_TERMS:
        return False

    lowered = query.lower()
    asks_for_complete_sequence = bool(normalized & {"all", "complete", "each", "entire", "every", "seven"})
    mentions_stage_pipeline = "stage" in normalized and (
        "pipeline" in normalized or "process" in normalized or asks_for_complete_sequence
    )
    mentions_steps_for_fine_tuning = "step" in normalized and {"fine", "tun"} <= normalized

    if re.search(r"\bstage\s+\d+\b", lowered) and not asks_for_complete_sequence:
        return False
    return mentions_stage_pipeline or mentions_steps_for_fine_tuning


def _dedupe_candidates(candidates: list[SearchResult]) -> list[SearchResult]:
    by_id: dict[str, SearchResult] = {}
    for candidate in candidates:
        key = candidate.id or f"{candidate.doc_path}:{candidate.chunk_index}"
        existing = by_id.get(key)
        if existing is None or candidate.score > existing.score:
            by_id[key] = candidate
    return list(by_id.values())


def _select_sequence_context(
    query: str,
    candidates: list[SearchResult],
    max_results: int,
) -> list[SearchResult]:
    if max_results <= 0:
        return []

    wants_details = _wants_sequence_details(query)
    if not wants_details:
        compact = _select_compact_stage_overview(candidates, max_results)
        if compact:
            return compact

    by_stage: dict[int, tuple[float, SearchResult]] = {}
    for result in candidates:
        for stage_number in _stage_numbers(result.text):
            if stage_number <= 0:
                continue
            score = _stage_context_score(result, stage_number, wants_details=wants_details)
            current = by_stage.get(stage_number)
            if current is None or score > current[0]:
                by_stage[stage_number] = (score, result)

    if len(by_stage) < 3:
        return []

    ordered: list[SearchResult] = []
    seen: set[str] = set()
    for stage_number in sorted(by_stage):
        result = by_stage[stage_number][1]
        key = result.id or f"{result.doc_path}:{result.chunk_index}"
        if key in seen:
            continue
        seen.add(key)
        ordered.append(result)
    return ordered[:max_results]


def _select_compact_stage_overview(candidates: list[SearchResult], max_results: int) -> list[SearchResult]:
    overview_candidates = [
        (
            len(_stage_numbers(result.text)),
            result.score + (0.3 if "seven stage" in result.text.lower() else 0.0),
            result,
        )
        for result in candidates
        if len(_stage_numbers(result.text)) >= 5
    ]
    overview_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not overview_candidates:
        return []

    selected = [overview_candidates[0][2]]
    for _, _, result in overview_candidates[1:]:
        if len(selected) >= max_results:
            break
        if result.id != selected[0].id:
            selected.append(result)
        if len(selected) >= 2:
            break
    return selected


def _wants_sequence_details(query: str) -> bool:
    normalized = {_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(query.lower())}
    return bool(normalized & DETAIL_QUERY_TERMS)


def _stage_numbers(text: str) -> set[int]:
    return {
        int(match.group(1))
        for match in STAGE_RE.finditer(text)
    }


def _stage_context_score(result: SearchResult, stage_number: int, wants_details: bool) -> float:
    text = result.text.lower()
    compact_text = re.sub(r"\s+", " ", text)
    score = result.score

    if re.search(rf"\bchapter\s+\d+\s+stage\s+{stage_number}\b", compact_text):
        score += 0.75
    if re.search(rf"\b\d+\.\d+\s+steps involved\b", compact_text):
        score += 0.45
    if "steps involved" in compact_text:
        score += 0.35
    if wants_details and len(_stage_numbers(result.text)) > 2:
        score -= 0.40
    if _looks_like_table_of_contents(result.text):
        score -= 0.70 if wants_details else 0.10
    if _source_position(result.doc_path) > 5:
        score += 0.08
    return score


def _looks_like_table_of_contents(text: str) -> bool:
    return ". . ." in text and len(_stage_numbers(text)) >= 3


def _bm25_scores(query_terms: list[str], candidates: list[SearchResult]) -> list[float]:
    query_counter = Counter(query_terms)
    doc_counters = [Counter(meaningful_tokens(result.text)) for result in candidates]
    doc_lengths = [sum(counter.values()) or 1 for counter in doc_counters]
    avg_doc_length = sum(doc_lengths) / max(1, len(doc_lengths))
    doc_freq: dict[str, int] = {}

    for term in query_counter:
        doc_freq[term] = sum(1 for counter in doc_counters if term in counter)

    scores: list[float] = []
    k1 = 1.4
    b = 0.72
    total_docs = max(1, len(candidates))
    for counter, doc_length in zip(doc_counters, doc_lengths):
        score = 0.0
        for term, query_count in query_counter.items():
            tf = counter.get(term, 0)
            if tf <= 0:
                continue
            idf = math.log(1 + (total_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            denom = tf + k1 * (1 - b + b * doc_length / avg_doc_length)
            score += query_count * idf * ((tf * (k1 + 1)) / denom)
        scores.append(score)
    return scores


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if math.isclose(low, high):
        return [0.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def _phrase_score(query: str, text: str) -> float:
    query_tokens = meaningful_tokens(query)
    text_lower = " ".join(meaningful_tokens(text))
    if not query_tokens or not text_lower:
        return 0.0
    if " ".join(query_tokens) in text_lower:
        return 1.0
    bigrams = [" ".join(pair) for pair in zip(query_tokens, query_tokens[1:])]
    if not bigrams:
        return 0.0
    matches = sum(1 for bigram in bigrams if bigram in text_lower)
    return matches / len(bigrams)


def _source_score(query_terms: list[str], doc_path: str) -> float:
    source_terms = set(meaningful_tokens(doc_path))
    if not source_terms:
        return 0.0
    matches = sum(1 for term in set(query_terms) if term in source_terms)
    return matches / max(1, len(set(query_terms)))


def _overview_score(doc_path: str) -> float:
    position = _source_position(doc_path)
    if position <= 0:
        return 0.0
    return 1.0 / math.sqrt(position)


def _source_position(doc_path: str) -> int:
    page = PAGE_RE.search(doc_path)
    if page:
        return int(page.group(1))
    page_index = PAGE_INDEX_RE.search(doc_path)
    if page_index:
        return int(page_index.group(1)) + 1
    return 0


def _normalize_token(token: str) -> str:
    token = token.lower().strip("_")
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token
