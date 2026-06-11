from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .embeddings import Embedder, HashingEmbedder, cosine_similarity
from .retrieval import hybrid_rerank


@dataclass(frozen=True)
class SearchResult:
    id: str
    doc_path: str
    chunk_index: int
    text: str
    score: float


class VectorStore:
    def __init__(self, db_path: Path, embedder: Embedder | None = None) -> None:
        self.db_path = db_path
        self.embedder = embedder or HashingEmbedder()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.connection.close()

    def clear(self) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM chunks")
            self.connection.execute("DELETE FROM metadata")
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                ("embedder", self.embedder.name),
            )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        rows = []
        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = f"{chunk.doc_path}:{chunk.chunk_index}"
            rows.append(
                (
                    chunk_id,
                    chunk.doc_path,
                    chunk.chunk_index,
                    chunk.text,
                    _pack_embedding(embedding),
                )
            )

        with self.connection:
            self.connection.executemany(
                """
                INSERT OR REPLACE INTO chunks(id, doc_path, chunk_index, text, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                ("embedder", self.embedder.name),
            )
        return len(rows)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_embedding = self.embedder.embed_query(query)
        rows = self.connection.execute(
            "SELECT id, doc_path, chunk_index, text, embedding FROM chunks"
        ).fetchall()

        results: list[SearchResult] = []
        for row in rows:
            embedding = _unpack_embedding(row["embedding"])
            score = cosine_similarity(query_embedding, embedding)
            results.append(
                SearchResult(
                    id=row["id"],
                    doc_path=row["doc_path"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                    score=score,
                )
            )

        return hybrid_rerank(query, results, top_k=top_k)

    def count_chunks(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()
        return int(row["count"])

    def _init_schema(self) -> None:
        with self.connection:
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            self.connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_path ON chunks(doc_path)"
            )


def _pack_embedding(values: list[float]) -> bytes:
    return struct.pack(f"{len(values)}f", *values)


def _unpack_embedding(blob: bytes) -> list[float]:
    if len(blob) % 4 != 0:
        raise ValueError("invalid embedding blob")
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))
