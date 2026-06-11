from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Protocol


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class Embedder(Protocol):
    @property
    def name(self) -> str:
        ...

    @property
    def dimension(self) -> int:
        ...

    def embed(self, text: str) -> list[float]:
        ...

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass(frozen=True)
class HashingEmbedder:
    """A deterministic, no-dependency bag-of-terms embedder."""

    dimension: int = 768

    @property
    def name(self) -> str:
        return f"hashing-v1:{self.dimension}"

    def embed(self, text: str) -> list[float]:
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")

        values = [0.0] * self.dimension
        tokens = [match.group(0).lower() for match in TOKEN_RE.finditer(text)]
        for token in tokens:
            self._add_feature(values, token, 1.0)

        for first, second in zip(tokens, tokens[1:]):
            self._add_feature(values, f"{first} {second}", 0.65)

        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0:
            return values
        return [value / norm for value in values]

    def _add_feature(self, values: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        index = raw % self.dimension
        sign = 1.0 if raw & (1 << 63) else -1.0
        values[index] += sign * weight

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_many(texts)


class FastEmbedder:
    """Pretrained semantic embeddings via Qdrant FastEmbed."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str = "",
        batch_size: int = 32,
        providers: list[str] | None = None,
        cuda: bool | None = None,
        device_ids: list[int] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.providers = providers or []
        self.cuda = cuda
        self.device_ids = device_ids or []
        self._model = None
        self._dimension: int | None = None

    @property
    def name(self) -> str:
        return f"fastembed:{self.model_name}"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self.embed("dimension probe"))
        return self._dimension

    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed_query([text])
        return [_normalize_vector(vector) for vector in vectors][0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._embed_documents(texts)
        return [_normalize_vector(vector) for vector in vectors]

    def _embed_query(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        if hasattr(model, "query_embed"):
            embedded = model.query_embed(texts)
        else:
            embedded = model.embed(texts, batch_size=max(1, self.batch_size))
        return [_to_float_list(vector) for vector in embedded]

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        if hasattr(model, "passage_embed"):
            embedded = model.passage_embed(texts, batch_size=max(1, self.batch_size))
        else:
            embedded = model.embed(texts, batch_size=max(1, self.batch_size))
        return [_to_float_list(vector) for vector in embedded]

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "FastEmbed is required for semantic embeddings. Install it with: "
                "pip install fastembed"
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
        self._model = TextEmbedding(**kwargs)
        return self._model


def make_embedder() -> Embedder:
    provider = os.getenv("RAG_EMBEDDING_PROVIDER", "fastembed").strip().lower()
    if provider in {"hash", "hashing", "local-hash"}:
        return HashingEmbedder(dimension=_env_int("RAG_HASH_EMBED_DIM", 768))
    if provider in {"fastembed", "semantic"}:
        return FastEmbedder(
            model_name=os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
            or "BAAI/bge-small-en-v1.5",
            cache_dir=os.getenv("RAG_EMBEDDING_CACHE_DIR", "").strip(),
            batch_size=_env_int("RAG_EMBEDDING_BATCH_SIZE", 32),
            providers=_env_csv("RAG_EMBEDDING_PROVIDERS"),
            cuda=_env_bool_or_none("RAG_EMBEDDING_CUDA"),
            device_ids=_env_ints("RAG_EMBEDDING_DEVICE_IDS"),
        )
    raise ValueError(
        f"Unsupported RAG_EMBEDDING_PROVIDER={provider!r}. Use 'fastembed' or 'hashing'."
    )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _to_float_list(vector) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]


def _normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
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
