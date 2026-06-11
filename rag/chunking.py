from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_path: str
    chunk_index: int
    text: str


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    """Split text into readable overlapping chunks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = _best_boundary(normalized, start, end)
            if boundary > start:
                end = boundary

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        next_start = max(0, end - overlap)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def chunk_document(doc_path: str, text: str, chunk_size: int = 1200, overlap: int = 180) -> list[Chunk]:
    return [
        Chunk(doc_path=doc_path, chunk_index=index, text=chunk)
        for index, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap))
    ]


def _best_boundary(text: str, start: int, end: int) -> int:
    window_start = max(start + 1, end - 420)
    candidates = [
        text.rfind("\n\n", window_start, end),
        text.rfind(". ", window_start, end),
        text.rfind("\n", window_start, end),
        text.rfind(" ", window_start, end),
    ]
    boundary = max(candidates)
    if boundary == -1:
        return end
    return boundary + 1
