from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_ENV_FILE = Path(".env")


@dataclass(frozen=True)
class RagSettings:
    backend: str = "auto"
    sqlite_db: str = ".rag/index.sqlite3"
    milvus_uri: str = ""
    milvus_host: str = ""
    milvus_port: int = 19530
    milvus_username: str = ""
    milvus_password: str = ""
    milvus_token: str = ""
    milvus_db: str = "rag"
    milvus_collection: str = "rag_chunking"
    milvus_bootstrap_db: str = "default"
    milvus_timeout: float = 10.0
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout: float = 180.0
    ocr_base_url: str = "http://10.120.130.48:11435/v1"
    ocr_model: str = "olmOCR-2-7B"
    ocr_api_key: str = ""
    ocr_timeout: float = 30.0
    upload_dir: str = "uploads"

    @classmethod
    def from_env(cls) -> "RagSettings":
        return cls(
            backend=os.getenv("RAG_BACKEND", "auto"),
            sqlite_db=os.getenv("RAG_SQLITE_DB", ".rag/index.sqlite3"),
            milvus_uri=os.getenv("MILVUS_URI", ""),
            milvus_host=os.getenv("MILVUS_HOST", ""),
            milvus_port=env_int("MILVUS_PORT", 19530),
            milvus_username=os.getenv("MILVUS_USER", os.getenv("MILVUS_USERNAME", "")),
            milvus_password=os.getenv("MILVUS_PASSWORD", os.getenv("MILVUS_PW", "")),
            milvus_token=os.getenv("MILVUS_TOKEN", ""),
            milvus_db=os.getenv("MILVUS_DB", "rag"),
            milvus_collection=os.getenv("MILVUS_COLLECTION", "rag_chunking"),
            milvus_bootstrap_db=os.getenv("MILVUS_BOOTSTRAP_DB", "default"),
            milvus_timeout=env_float("MILVUS_TIMEOUT", 10.0),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_timeout=env_float("LLM_TIMEOUT", 180.0),
            ocr_base_url=os.getenv("OCR_BASE_URL", "http://10.120.130.48:11435/v1"),
            ocr_model=os.getenv("OCR_MODEL", "olmOCR-2-7B"),
            ocr_api_key=os.getenv("OCR_API_KEY", ""),
            ocr_timeout=env_float("OCR_TIMEOUT", 30.0),
            upload_dir=os.getenv("UPLOAD_DIR", "uploads"),
        )


def load_project_env(path: Path = DEFAULT_ENV_FILE, override: bool = False) -> None:
    """Load KEY=VALUE pairs from a local .env file without adding a dependency."""
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_inline_comment(value.strip())
        value = _strip_quotes(value)
        if key and (override or key not in os.environ):
            os.environ[key] = value


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _strip_inline_comment(value: str) -> str:
    in_single = False
    in_double = False
    for index, char in enumerate(value):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            if index == 0 or value[index - 1].isspace():
                return value[:index].rstrip()
    return value
