from __future__ import annotations

import logging
import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .store import SearchResult

from .retrieval import is_broad_query, is_metadata_query


logger = logging.getLogger("rag.reranking")

DEFAULT_RERANK_CANDIDATES = 30
DEFAULT_RERANK_MODEL = "colbert-ir/colbertv2.0"


def rerank_search_results(query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
    if top_k <= 0 or not results:
        return []
    provider = os.getenv("RAG_RERANK_PROVIDER", "").strip().lower()
    if provider in {"", "none", "off", "false", "0"}:
        return results[:top_k]
    if is_metadata_query(query) or is_broad_query(query):
        return results[:top_k]
    if provider not in {"late-interaction", "colbert", "fastembed-colbert"}:
        logger.warning("Unsupported RAG_RERANK_PROVIDER=%r; using hybrid ranking only", provider)
        return results[:top_k]

    try:
        reranker = LateInteractionReranker.from_env()
        return reranker.rerank(query, results, top_k=top_k)
    except Exception:
        logger.exception("Late-interaction rerank failed; using hybrid ranking only")
        return results[:top_k]


class LateInteractionReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        cache_dir: str = "",
        batch_size: int = 16,
        weight: float = 0.82,
        providers: list[str] | None = None,
        cuda: bool | None = None,
        device_ids: list[int] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.batch_size = max(1, batch_size)
        self.weight = min(1.0, max(0.0, weight))
        self.providers = providers or []
        self.cuda = cuda
        self.device_ids = device_ids or []
        self._model = None

    @classmethod
    def from_env(cls) -> LateInteractionReranker:
        return cls(
            model_name=os.getenv("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL).strip()
            or DEFAULT_RERANK_MODEL,
            cache_dir=os.getenv("RAG_RERANK_CACHE_DIR", os.getenv("RAG_EMBEDDING_CACHE_DIR", "")).strip(),
            batch_size=_env_int("RAG_RERANK_BATCH_SIZE", 16),
            weight=_env_float("RAG_RERANK_WEIGHT", 0.82),
            providers=_env_csv("RAG_RERANK_PROVIDERS"),
            cuda=_env_bool_or_none("RAG_RERANK_CUDA"),
            device_ids=_env_ints("RAG_RERANK_DEVICE_IDS"),
        )

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if top_k <= 0 or not results:
            return []
        query_embedding = self._query_embedding(query)
        passages = [_rerank_text(result) for result in results]
        passage_embeddings = self._passage_embeddings(passages)
        late_scores = [
            _late_interaction_score(query_embedding, passage_embedding)
            for passage_embedding in passage_embeddings
        ]
        blended_scores = _blend_scores(
            base_scores=[result.score for result in results],
            rerank_scores=late_scores,
            rerank_weight=self.weight,
        )
        reranked = [
            replace(result, score=round(score, 6))
            for result, score in zip(results, blended_scores)
        ]
        reranked.sort(key=lambda result: result.score, reverse=True)
        return reranked[:top_k]

    def _query_embedding(self, query: str):
        model = self._load_model()
        return next(iter(model.query_embed(query)))

    def _passage_embeddings(self, passages: list[str]) -> list:
        model = self._load_model()
        return list(model.passage_embed(passages, batch_size=self.batch_size))

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from fastembed import LateInteractionTextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "FastEmbed late-interaction reranking requires fastembed. "
                "Install it with: pip install fastembed"
            ) from exc

        kwargs = {"model_name": self.model_name}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        if self.providers:
            kwargs["providers"] = self.providers
        if self.cuda is not None:
            kwargs["cuda"] = self.cuda
        if self.device_ids:
            kwargs["device_ids"] = self.device_ids
        self._model = LateInteractionTextEmbedding(**kwargs)
        return self._model


def _rerank_text(result: SearchResult) -> str:
    return f"{result.doc_path}\n\n{result.text}".strip()


def _late_interaction_score(query_embedding, passage_embedding) -> float:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Late-interaction reranking requires numpy") from exc

    query = np.asarray(query_embedding, dtype=np.float32)
    passage = np.asarray(passage_embedding, dtype=np.float32)
    if query.ndim != 2 or passage.ndim != 2 or query.size == 0 or passage.size == 0:
        return 0.0
    similarities = query @ passage.T
    if similarities.size == 0:
        return 0.0
    return float(similarities.max(axis=1).sum() / max(1, query.shape[0]))


def _blend_scores(
    base_scores: list[float],
    rerank_scores: list[float],
    rerank_weight: float,
) -> list[float]:
    if len(base_scores) != len(rerank_scores):
        raise ValueError("base_scores and rerank_scores must have the same length")
    base = _normalize_scores(base_scores)
    rerank = _normalize_scores(rerank_scores)
    weight = min(1.0, max(0.0, rerank_weight))
    return [
        weight * rerank_score + (1.0 - weight) * base_score
        for base_score, rerank_score in zip(base, rerank)
    ]


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    finite_scores = [score for score in scores if math.isfinite(score)]
    if not finite_scores:
        return [0.0 for _ in scores]
    low = min(finite_scores)
    high = max(finite_scores)
    if math.isclose(low, high):
        return [0.0 for _ in scores]
    return [
        0.0 if not math.isfinite(score) else (score - low) / (high - low)
        for score in scores
    ]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_csv(name: str) -> list[str]:
    value = os.getenv(name, "").strip()
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _env_ints(name: str) -> list[int]:
    values: list[int] = []
    for item in _env_csv(name):
        try:
            values.append(int(item))
        except ValueError:
            continue
    return values


def _env_bool_or_none(name: str) -> bool | None:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return None
    if value in {"1", "true", "yes", "on", "cuda", "gpu"}:
        return True
    if value in {"0", "false", "no", "off", "cpu"}:
        return False
    return None
