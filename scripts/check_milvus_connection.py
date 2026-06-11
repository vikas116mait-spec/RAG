from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import RagSettings, load_project_env  # noqa: E402
from rag.milvus_check import check_milvus_connection  # noqa: E402


def main() -> int:
    load_project_env(PROJECT_ROOT / ".env")
    settings = RagSettings.from_env()
    return check_milvus_connection(settings)


if __name__ == "__main__":
    raise SystemExit(main())
