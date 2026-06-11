from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .chunking import chunk_document
from .config import RagSettings, env_float, env_int, load_project_env
from .documents import iter_documents
from .generation import generate_answer
from .milvus_check import check_milvus_connection
from .milvus_store import MilvusConfig, MilvusVectorStore
from .ocr_client import check_ocr
from .store import SearchResult, VectorStore


DEFAULT_SETTINGS = RagSettings()
DEFAULT_DB = Path(DEFAULT_SETTINGS.sqlite_db)
DEFAULT_MILVUS_COLLECTION = DEFAULT_SETTINGS.milvus_collection
DEFAULT_MILVUS_DB = DEFAULT_SETTINGS.milvus_db
DEFAULT_MILVUS_PORT = DEFAULT_SETTINGS.milvus_port


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 2
    return args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A small local RAG starter.")
    subparsers = parser.add_subparsers(dest="command")

    ingest = subparsers.add_parser("ingest", help="Index documents into the vector store.")
    ingest.add_argument("path", type=Path, help="File or directory to index.")
    _add_store_args(ingest)
    ingest.add_argument("--chunk-size", type=int, default=1200, help="Chunk size in characters.")
    ingest.add_argument("--overlap", type=int, default=180, help="Chunk overlap in characters.")
    ingest.add_argument("--append", action="store_true", help="Append to the existing index.")
    ingest.set_defaults(handler=handle_ingest)

    search = subparsers.add_parser("search", help="Retrieve relevant chunks.")
    search.add_argument("query", help="Search query.")
    _add_store_args(search)
    search.add_argument("--top-k", type=int, default=5, help="Number of chunks to return.")
    search.set_defaults(handler=handle_search)

    ask = subparsers.add_parser("ask", help="Retrieve chunks and optionally generate an answer.")
    ask.add_argument("question", help="Question to answer.")
    _add_store_args(ask)
    ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    ask.add_argument("--no-generate", action="store_true", help="Only show retrieved context.")
    ask.set_defaults(handler=handle_ask)

    init_milvus = subparsers.add_parser(
        "init-milvus",
        help="Create the configured Milvus database and collection.",
    )
    _add_store_args(init_milvus, default_milvus_db=DEFAULT_MILVUS_DB)
    init_milvus.set_defaults(handler=handle_init_milvus)

    inspect_milvus = subparsers.add_parser(
        "inspect-milvus",
        help="List Milvus databases and collections.",
    )
    _add_store_args(inspect_milvus, default_milvus_db=DEFAULT_MILVUS_DB)
    inspect_milvus.add_argument(
        "--details",
        action="store_true",
        help="Show collection field details.",
    )
    inspect_milvus.set_defaults(handler=handle_inspect_milvus)

    check_milvus = subparsers.add_parser(
        "check-milvus",
        help="Diagnose Milvus DNS, TCP, and client connectivity.",
    )
    _add_store_args(check_milvus, default_milvus_db=DEFAULT_MILVUS_DB)
    check_milvus.set_defaults(handler=handle_check_milvus)

    check_ocr_parser = subparsers.add_parser(
        "check-ocr",
        help="Test the configured OCR chat endpoint.",
    )
    check_ocr_parser.set_defaults(handler=handle_check_ocr)

    return parser


def _add_store_args(parser: argparse.ArgumentParser, default_milvus_db: str = "") -> None:
    parser.add_argument(
        "--backend",
        choices=("auto", "sqlite", "milvus"),
        default=os.getenv("RAG_BACKEND", "auto"),
        help="Storage backend. In auto mode, MILVUS_URI selects Milvus; otherwise SQLite is used.",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite index path.")
    parser.add_argument("--milvus-uri", default=os.getenv("MILVUS_URI"), help="Milvus URI.")
    parser.add_argument(
        "--milvus-host",
        default=os.getenv("MILVUS_HOST"),
        help="Milvus host. Used when --milvus-uri is not provided.",
    )
    parser.add_argument(
        "--milvus-port",
        type=int,
        default=env_int("MILVUS_PORT", DEFAULT_MILVUS_PORT),
        help=f"Milvus port. Defaults to {DEFAULT_MILVUS_PORT} when --milvus-host is used.",
    )
    parser.add_argument(
        "--milvus-user",
        default=os.getenv("MILVUS_USER", os.getenv("MILVUS_USERNAME", "")),
        help="Milvus username, if authentication is enabled.",
    )
    parser.add_argument(
        "--milvus-password",
        default=os.getenv("MILVUS_PASSWORD", os.getenv("MILVUS_PW", "")),
        help="Milvus password, if authentication is enabled.",
    )
    parser.add_argument(
        "--milvus-token",
        default=os.getenv("MILVUS_TOKEN", ""),
        help="Milvus token, if authentication is enabled.",
    )
    parser.add_argument(
        "--milvus-db",
        default=os.getenv("MILVUS_DB", default_milvus_db),
        help="Milvus database name.",
    )
    parser.add_argument(
        "--milvus-bootstrap-db",
        default=os.getenv("MILVUS_BOOTSTRAP_DB", "default"),
        help="Existing Milvus database used while creating --milvus-db.",
    )
    parser.add_argument(
        "--collection",
        dest="milvus_collection",
        default=os.getenv("MILVUS_COLLECTION", DEFAULT_MILVUS_COLLECTION),
        help="Milvus collection name.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=env_float("MILVUS_TIMEOUT", DEFAULT_SETTINGS.milvus_timeout),
        help="Milvus request timeout in seconds.",
    )


def handle_ingest(args: argparse.Namespace) -> int:
    if not args.path.exists():
        print(f"Path does not exist: {args.path}", file=sys.stderr)
        return 1

    docs = iter_documents(args.path)
    if not docs:
        print(f"No supported documents found under {args.path}", file=sys.stderr)
        return 1

    try:
        store = _open_store(args, create_database=True)
    except Exception as exc:
        print(f"Store error: {exc}", file=sys.stderr)
        return 1

    try:
        try:
            if not args.append:
                store.clear()

            chunks = []
            for doc in docs:
                chunks.extend(
                    chunk_document(
                        doc.path,
                        doc.text,
                        chunk_size=args.chunk_size,
                        overlap=args.overlap,
                    )
                )

            indexed = store.add_chunks(chunks)
            print(f"Indexed {indexed} chunks from {len(docs)} documents into {_store_label(args)}")
            return 0
        except Exception as exc:
            print(f"Store error: {exc}", file=sys.stderr)
            return 1
    finally:
        store.close()


def handle_init_milvus(args: argparse.Namespace) -> int:
    if not _milvus_uri(args):
        print(
            "Milvus init requires --milvus-uri or --milvus-host/--milvus-port.",
            file=sys.stderr,
        )
        return 1

    try:
        store = _open_store(args, create_database=True, force_milvus=True)
        try:
            store.ensure_collection()
            db_label = args.milvus_db.strip() or "default"
            print(
                "Milvus ready: "
                f"database={db_label}, collection={args.milvus_collection}, uri={_milvus_uri(args)}"
            )
            return 0
        finally:
            store.close()
    except Exception as exc:
        print(f"Store error: {exc}", file=sys.stderr)
        return 1


def handle_inspect_milvus(args: argparse.Namespace) -> int:
    if not _milvus_uri(args):
        print(
            "Milvus inspect requires --milvus-uri or --milvus-host/--milvus-port.",
            file=sys.stderr,
        )
        return 1

    try:
        store = _open_store(args, force_milvus=True)
        try:
            active_db = _clean(args.milvus_db) or "default"
            print(f"Milvus URI: {_milvus_uri(args)}")
            print(f"Active database: {active_db}")
            print("Databases:")
            for database in store.list_databases():
                marker = "*" if database == active_db else "-"
                print(f"  {marker} {database}")

            collections = store.list_collections()
            if not collections:
                print("\nCollections: none")
                return 0

            print("\nCollections:")
            for collection in collections:
                stats = store.collection_stats(collection)
                row_count = stats.get("row_count", stats.get("num_entities", "?"))
                print(f"  - {collection} ({row_count} rows)")
                if args.details:
                    description = store.describe_collection(collection)
                    print(_format_collection_details(description))
            return 0
        finally:
            store.close()
    except Exception as exc:
        print(f"Store error: {exc}", file=sys.stderr)
        return 1


def handle_check_milvus(args: argparse.Namespace) -> int:
    settings = RagSettings(
        backend=args.backend,
        sqlite_db=str(args.db),
        milvus_uri=_milvus_uri(args),
        milvus_host=_clean(args.milvus_host),
        milvus_port=args.milvus_port or DEFAULT_MILVUS_PORT,
        milvus_username=_clean(args.milvus_user),
        milvus_password=_clean(args.milvus_password),
        milvus_token=_clean(args.milvus_token),
        milvus_db=_clean(args.milvus_db) or DEFAULT_MILVUS_DB,
        milvus_collection=_clean(args.milvus_collection) or DEFAULT_MILVUS_COLLECTION,
        milvus_bootstrap_db=_clean(args.milvus_bootstrap_db) or "default",
        milvus_timeout=args.timeout,
    )
    return check_milvus_connection(settings)


def handle_check_ocr(args: argparse.Namespace) -> int:
    settings = RagSettings.from_env()
    try:
        response = check_ocr(settings)
    except Exception as exc:
        print(f"OCR error: {exc}", file=sys.stderr)
        return 1

    print(f"OCR endpoint: {settings.ocr_base_url}")
    print(f"OCR model: {settings.ocr_model}")
    print(response.text)
    return 0


def handle_search(args: argparse.Namespace) -> int:
    try:
        results = _search_from_args(args, args.query, args.top_k)
    except Exception as exc:
        print(f"Store error: {exc}", file=sys.stderr)
        return 1
    if not results:
        print("No chunks found. Run `python -m rag ingest <path>` first.")
        return 1
    print(_format_results(results))
    return 0


def handle_ask(args: argparse.Namespace) -> int:
    try:
        results = _search_from_args(args, args.question, args.top_k)
    except Exception as exc:
        print(f"Store error: {exc}", file=sys.stderr)
        return 1
    if not results:
        print("No chunks found. Run `python -m rag ingest <path>` first.")
        return 1

    try:
        generated = None if args.no_generate else generate_answer(args.question, results)
    except Exception as exc:
        print(f"Generator error: {exc}", file=sys.stderr)
        generated = None
    if generated is None:
        print("No generator configured, so here are the most relevant chunks:\n")
        print(_format_results(results))
        return 0

    print(generated.text)
    print(f"\nGenerated with {generated.provider}:{generated.model}")
    print("\nSources:")
    for index, result in enumerate(results, start=1):
        print(f"[{index}] {result.doc_path}#chunk-{result.chunk_index} score={result.score:.3f}")
    return 0


def _search_from_args(args: argparse.Namespace, query: str, top_k: int) -> list[SearchResult]:
    store = _open_store(args)
    try:
        if store.count_chunks() == 0:
            return []
        return store.search(query, top_k=top_k)
    finally:
        store.close()


def _open_store(
    args: argparse.Namespace,
    create_database: bool = False,
    force_milvus: bool = False,
):
    if force_milvus or _use_milvus(args):
        uri = _milvus_uri(args)
        if not uri:
            raise RuntimeError(
                "Milvus backend selected but no URI was provided. "
                "Set MILVUS_URI, pass --milvus-uri, or pass --milvus-host."
            )
        return MilvusVectorStore(
            MilvusConfig(
                uri=uri,
                collection_name=_clean(args.milvus_collection) or DEFAULT_MILVUS_COLLECTION,
                token=args.milvus_token,
                user=args.milvus_user,
                password=args.milvus_password,
                db_name=args.milvus_db,
                bootstrap_db_name=args.milvus_bootstrap_db,
                timeout=args.timeout,
            ),
            create_database=create_database,
        )
    return VectorStore(args.db)


def _milvus_uri(args: argparse.Namespace) -> str:
    explicit_uri = _clean(args.milvus_uri)
    if explicit_uri:
        return explicit_uri

    host = _clean(args.milvus_host)
    if not host:
        return ""
    port = args.milvus_port or DEFAULT_MILVUS_PORT
    return f"http://{host}:{port}"


def _use_milvus(args: argparse.Namespace) -> bool:
    return args.backend == "milvus" or (args.backend == "auto" and bool(_milvus_uri(args)))


def _store_label(args: argparse.Namespace) -> str:
    if _use_milvus(args):
        collection = _clean(args.milvus_collection) or DEFAULT_MILVUS_COLLECTION
        db_name = _clean(args.milvus_db) or "default"
        return f"Milvus database {db_name}, collection {collection} at {_milvus_uri(args)}"
    return str(args.db)


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _format_results(results: list[SearchResult]) -> str:
    blocks = []
    for index, result in enumerate(results, start=1):
        snippet = result.text
        if len(snippet) > 900:
            snippet = snippet[:897].rstrip() + "..."
        blocks.append(
            f"[{index}] {result.doc_path}#chunk-{result.chunk_index} "
            f"score={result.score:.3f}\n{snippet}"
        )
    return "\n\n".join(blocks)


def _format_collection_details(description: dict) -> str:
    fields = description.get("fields", [])
    if not fields:
        return "    fields: unavailable"

    lines = ["    fields:"]
    for field in fields:
        name = field.get("name", field.get("field_name", "?"))
        data_type = field.get("type", field.get("data_type", "?"))
        params = field.get("params", {}) or {}
        extras = []
        if field.get("is_primary"):
            extras.append("primary")
        if "dim" in params:
            extras.append(f"dim={params['dim']}")
        if "max_length" in params:
            extras.append(f"max_length={params['max_length']}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"      - {name}: {data_type}{suffix}")
    return "\n".join(lines)
