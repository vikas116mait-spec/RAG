from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass

from .chunking import Chunk
from .embeddings import Embedder, make_embedder
from .retrieval import hybrid_rerank
from .reranking import DEFAULT_RERANK_CANDIDATES, rerank_search_results
from .store import SearchResult


ID_MAX_LENGTH = 64
DOC_PATH_MAX_LENGTH = 4096
TEXT_MAX_LENGTH = 65535
BATCH_SIZE = 100
DEFAULT_VECTOR_CANDIDATES = 80
DEFAULT_LEXICAL_SCAN_LIMIT = 5000
DEFAULT_MILVUS_QUERY_WINDOW_LIMIT = 16384
DEFAULT_MILVUS_INDEX_TYPE = "DISKANN"
DEFAULT_MILVUS_METRIC_TYPE = "COSINE"
DEFAULT_DISKANN_SEARCH_LIST = 200

logger = logging.getLogger("rag.milvus_store")


@dataclass(frozen=True)
class MilvusConfig:
    uri: str
    collection_name: str = "rag_chunking"
    token: str = ""
    user: str = ""
    password: str = ""
    db_name: str = ""
    bootstrap_db_name: str = "default"
    timeout: float = 10.0


class MilvusVectorStore:
    def __init__(
        self,
        config: MilvusConfig,
        embedder: Embedder | None = None,
        create_database: bool = False,
    ) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError(
                "The Milvus backend requires pymilvus. Install it with: "
                'pip install -e ".[milvus]"'
            ) from exc

        self.config = config
        self.embedder = embedder or make_embedder()
        if create_database:
            self.ensure_database(config)
        self.client = MilvusClient(**_client_kwargs(config, db_name=config.db_name))

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def ensure_database(config: MilvusConfig) -> None:
        target_db = _clean(config.db_name)
        if not target_db or target_db == "default":
            return

        from pymilvus import MilvusClient

        bootstrap_db = _clean(config.bootstrap_db_name) or "default"
        client = MilvusClient(**_client_kwargs(config, db_name=bootstrap_db))
        try:
            databases = client.list_databases(timeout=config.timeout)
            if target_db not in databases:
                client.create_database(db_name=target_db, timeout=config.timeout)
        finally:
            client.close()

    def ensure_collection(self) -> None:
        self._ensure_collection()

    def list_databases(self) -> list[str]:
        return self.client.list_databases(timeout=self.config.timeout)

    def list_collections(self) -> list[str]:
        return self.client.list_collections(timeout=self.config.timeout)

    def describe_collection(self, collection_name: str) -> dict:
        return self.client.describe_collection(
            collection_name=collection_name,
            timeout=self.config.timeout,
        )

    def collection_stats(self, collection_name: str) -> dict:
        return self.client.get_collection_stats(
            collection_name=collection_name,
            timeout=self.config.timeout,
        )

    def clear(self) -> None:
        if self.client.has_collection(self.config.collection_name, timeout=self.config.timeout):
            self.client.drop_collection(self.config.collection_name, timeout=self.config.timeout)
            self._wait_for_collection_absent()
        self._ensure_collection()

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        self._ensure_collection()
        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        rows = [
            self._row_from_chunk(chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        ]
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]
            self.client.upsert(
                collection_name=self.config.collection_name,
                data=batch,
                timeout=self.config.timeout,
            )
        self.client.flush(self.config.collection_name, timeout=self.config.timeout)
        return len(rows)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.client.has_collection(self.config.collection_name, timeout=self.config.timeout):
            return []

        self._ensure_collection()
        _disable_pymilvus_scipy_detection()
        query_embedding = self.embedder.embed_query(query)
        vector_limit = max(top_k, _env_int("RAG_VECTOR_CANDIDATES", max(DEFAULT_VECTOR_CANDIDATES, top_k * 10)))
        hits = self.client.search(
            collection_name=self.config.collection_name,
            data=[query_embedding],
            anns_field="embedding",
            limit=vector_limit,
            output_fields=["doc_path", "chunk_index", "text"],
            search_params=_milvus_search_params(vector_limit),
            timeout=self.config.timeout,
        )
        first_result_set = hits[0] if hits else []
        candidates = [self._search_result_from_hit(hit) for hit in first_result_set]
        candidates.extend(self._lexical_scan_candidates())
        rerank_limit = max(top_k, _env_int("RAG_RERANK_CANDIDATES", DEFAULT_RERANK_CANDIDATES))
        hybrid_results = hybrid_rerank(query, candidates, top_k=rerank_limit)
        return rerank_search_results(query, hybrid_results, top_k=top_k)

    def count_chunks(self) -> int:
        if not self.client.has_collection(self.config.collection_name, timeout=self.config.timeout):
            return 0
        stats = self.client.get_collection_stats(
            self.config.collection_name,
            timeout=self.config.timeout,
        )
        row_count = stats.get("row_count", stats.get("num_entities", 0))
        return int(row_count)

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.config.collection_name, timeout=self.config.timeout):
            self._validate_embedding_dimension()
            self._validate_vector_index()
            self.client.load_collection(self.config.collection_name, timeout=self.config.timeout)
            return

        from pymilvus import DataType, MilvusClient

        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=ID_MAX_LENGTH,
        )
        schema.add_field(
            field_name="doc_path",
            datatype=DataType.VARCHAR,
            max_length=DOC_PATH_MAX_LENGTH,
        )
        schema.add_field(field_name="chunk_index", datatype=DataType.INT64)
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=TEXT_MAX_LENGTH,
        )
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.embedder.dimension,
        )

        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=_milvus_index_type(),
            metric_type=_milvus_metric_type(),
        )
        self.client.create_collection(
            collection_name=self.config.collection_name,
            schema=schema,
            index_params=index_params,
            timeout=self.config.timeout,
        )
        self.client.load_collection(self.config.collection_name, timeout=self.config.timeout)

    def _wait_for_collection_absent(self) -> None:
        deadline = time.monotonic() + self.config.timeout
        while time.monotonic() < deadline:
            collections = self.client.list_collections(timeout=self.config.timeout)
            if self.config.collection_name not in collections:
                return
            time.sleep(0.2)

    def _validate_embedding_dimension(self) -> None:
        current_dim = _collection_embedding_dim(
            self.client.describe_collection(
                collection_name=self.config.collection_name,
                timeout=self.config.timeout,
            )
        )
        if current_dim is None or current_dim == self.embedder.dimension:
            return
        raise RuntimeError(
            f"Milvus collection '{self.config.collection_name}' uses embedding dimension "
            f"{current_dim}, but the configured embedder '{self.embedder.name}' produces "
            f"{self.embedder.dimension}. Re-index the PDF with 'Replace current index' enabled."
        )

    def _validate_vector_index(self) -> None:
        desired = _milvus_index_type()
        if not desired:
            return
        current = _collection_vector_index_type(self.client, self.config.collection_name, self.config.timeout)
        if not current or current.upper() == desired.upper():
            return
        raise RuntimeError(
            f"Milvus collection '{self.config.collection_name}' uses vector index {current}, "
            f"but MILVUS_INDEX_TYPE={desired}. Re-index the PDF with 'Replace current index' "
            "enabled, or switch to a new collection name."
        )

    def _row_from_chunk(self, chunk: Chunk, embedding: list[float]) -> dict:
        _validate_varchar("doc_path", chunk.doc_path, DOC_PATH_MAX_LENGTH)
        _validate_varchar("text", chunk.text, TEXT_MAX_LENGTH)
        return {
            "id": _chunk_id(chunk),
            "doc_path": chunk.doc_path,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "embedding": embedding,
        }

    def _search_result_from_hit(self, hit: dict) -> SearchResult:
        entity = hit.get("entity", hit)
        return SearchResult(
            id=str(hit.get("id", entity.get("id", ""))),
            doc_path=str(entity.get("doc_path", "")),
            chunk_index=int(entity.get("chunk_index", 0)),
            text=str(entity.get("text", "")),
            score=float(hit.get("distance", hit.get("score", 0.0))),
        )

    def _lexical_scan_candidates(self) -> list[SearchResult]:
        scan_limit = _env_int("RAG_LEXICAL_SCAN_LIMIT", DEFAULT_LEXICAL_SCAN_LIMIT)
        query_window_limit = _env_int("RAG_MILVUS_QUERY_WINDOW_LIMIT", DEFAULT_MILVUS_QUERY_WINDOW_LIMIT)
        scan_limit = min(scan_limit, query_window_limit)
        if scan_limit <= 0:
            return []
        try:
            rows = self.client.query(
                collection_name=self.config.collection_name,
                filter="",
                output_fields=["id", "doc_path", "chunk_index", "text"],
                limit=scan_limit,
                timeout=self.config.timeout,
            )
        except Exception:
            logger.exception("Milvus lexical scan failed; falling back to vector-only candidates")
            return []

        return [
            SearchResult(
                id=str(row.get("id", "")),
                doc_path=str(row.get("doc_path", "")),
                chunk_index=int(row.get("chunk_index", 0)),
                text=str(row.get("text", "")),
                score=0.0,
            )
            for row in rows
        ]


def _chunk_id(chunk: Chunk) -> str:
    raw = f"{chunk.doc_path}:{chunk.chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_varchar(field_name: str, value: str, max_length: int) -> None:
    byte_length = len(value.encode("utf-8"))
    if byte_length > max_length:
        raise ValueError(
            f"{field_name} is {byte_length} bytes, which exceeds Milvus max_length "
            f"{max_length}. Use smaller chunks or shorter paths."
        )


def _collection_embedding_dim(description: dict) -> int | None:
    fields = description.get("fields") or description.get("schema", {}).get("fields") or []
    for field in fields:
        if not isinstance(field, dict) or field.get("name") != "embedding":
            continue
        params = field.get("params") or field.get("type_params") or {}
        dim = params.get("dim") or field.get("dim")
        if dim is None:
            continue
        try:
            return int(dim)
        except (TypeError, ValueError):
            return None
    return None


def _collection_vector_index_type(client, collection_name: str, timeout: float) -> str | None:
    try:
        indexes = client.list_indexes(collection_name, timeout=timeout)
    except TypeError:
        indexes = client.list_indexes(collection_name)
    except Exception:
        logger.exception("Could not list Milvus indexes for collection %s", collection_name)
        return None

    for index_name in indexes or []:
        try:
            try:
                description = client.describe_index(collection_name, index_name, timeout=timeout)
            except TypeError:
                description = client.describe_index(collection_name, index_name)
        except Exception:
            logger.exception("Could not describe Milvus index %s on %s", index_name, collection_name)
            continue
        if str(description.get("field_name") or "") != "embedding":
            continue
        index_type = description.get("index_type")
        return str(index_type).upper() if index_type else None
    return None


def _client_kwargs(config: MilvusConfig, db_name: str = "") -> dict:
    kwargs = {"uri": _clean(config.uri), "timeout": config.timeout}
    token = _clean(config.token)
    user = _clean(config.user)
    password = _clean(config.password)
    database = _clean(db_name)

    if token:
        kwargs["token"] = token
    else:
        if user:
            kwargs["user"] = user
        if password:
            kwargs["password"] = password
    if database:
        kwargs["db_name"] = database
    return kwargs


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _milvus_index_type() -> str:
    return os.getenv("MILVUS_INDEX_TYPE", DEFAULT_MILVUS_INDEX_TYPE).strip().upper()


def _milvus_metric_type() -> str:
    return os.getenv("MILVUS_METRIC_TYPE", DEFAULT_MILVUS_METRIC_TYPE).strip().upper()


def _milvus_search_params(limit: int) -> dict:
    index_type = _milvus_index_type()
    params = {}
    if index_type == "DISKANN":
        default_search_list = max(DEFAULT_DISKANN_SEARCH_LIST, limit)
        search_list = max(limit, _env_int("MILVUS_DISKANN_SEARCH_LIST", default_search_list))
        params["search_list"] = search_list
    return {"metric_type": _milvus_metric_type(), "params": params}


def _disable_pymilvus_scipy_detection() -> None:
    """Avoid optional SciPy sparse checks for this dense-vector-only app."""
    try:
        from pymilvus.client.utils import SciPyHelper
    except Exception:
        return

    SciPyHelper._checked = True
    SciPyHelper._matrix_available = False
    SciPyHelper._array_available = False
