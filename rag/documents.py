from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_EXTENSIONS = {
    ".csv",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".py",
    ".rst",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}

DEFAULT_EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".rag",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
}


@dataclass(frozen=True)
class Document:
    path: str
    text: str


def iter_documents(
    root: Path,
    extensions: set[str] | None = None,
    excluded_dirs: set[str] | None = None,
) -> list[Document]:
    extensions = extensions or DEFAULT_EXTENSIONS
    excluded_dirs = excluded_dirs or DEFAULT_EXCLUDED_DIRS

    if root.is_file():
        if root.suffix.lower() not in extensions:
            return []
        return [_document_from_path(root)] if root.stat().st_size > 0 else []

    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in excluded_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in extensions:
            continue
        if path.stat().st_size == 0:
            continue
        docs.append(_document_from_path(path))
    return docs


def _document_from_path(path: Path) -> Document:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return Document(path=str(path), text=text)
