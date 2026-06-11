from __future__ import annotations

import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

try:
    from .config import RagSettings, load_project_env
except ImportError:
    from config import RagSettings, load_project_env


@dataclass(frozen=True)
class Endpoint:
    uri: str
    host: str
    port: int


def check_milvus_connection(settings: RagSettings, output=sys.stdout) -> int:
    endpoint = _endpoint_from_settings(settings)
    if endpoint is None:
        print("FAIL config: set MILVUS_URI or MILVUS_HOST/MILVUS_PORT", file=output)
        return 2

    print("Milvus connection check", file=output)
    print(f"  uri: {endpoint.uri}", file=output)
    print(f"  database: {settings.milvus_db or 'default'}", file=output)
    print(f"  collection: {settings.milvus_collection}", file=output)
    print(f"  username: {_display(settings.milvus_username)}", file=output)
    print(f"  token: {_display_secret(settings.milvus_token)}", file=output)
    print(f"  timeout: {settings.milvus_timeout}", file=output)

    if not _check_dns(endpoint, output):
        return 3
    if not _check_tcp(endpoint, settings.milvus_timeout, output):
        return 4
    if not _check_pymilvus(output):
        return 5
    if not _check_client(settings, endpoint, output):
        return 6

    print("OK: Milvus is reachable and pymilvus connected successfully.", file=output)
    return 0


def _endpoint_from_settings(settings: RagSettings) -> Endpoint | None:
    if settings.milvus_uri.strip():
        parsed = urlparse(settings.milvus_uri.strip())
        if parsed.scheme and parsed.hostname:
            port = parsed.port or settings.milvus_port
            return Endpoint(uri=settings.milvus_uri.strip(), host=parsed.hostname, port=port)
        return None

    if settings.milvus_host.strip():
        host = settings.milvus_host.strip()
        port = settings.milvus_port
        return Endpoint(uri=f"http://{host}:{port}", host=host, port=port)

    return None


def _check_dns(endpoint: Endpoint, output) -> bool:
    print("\n[1/4] DNS lookup", file=output)
    try:
        addresses = socket.getaddrinfo(endpoint.host, endpoint.port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        print(f"FAIL dns: {endpoint.host} did not resolve: {exc}", file=output)
        return False

    unique_addresses = sorted({item[4][0] for item in addresses})
    print(f"OK dns: {endpoint.host} -> {', '.join(unique_addresses)}", file=output)
    return True


def _check_tcp(endpoint: Endpoint, timeout: float, output) -> bool:
    print("\n[2/4] TCP connection", file=output)
    try:
        with socket.create_connection((endpoint.host, endpoint.port), timeout=timeout):
            pass
    except OSError as exc:
        print(f"FAIL tcp: could not connect to {endpoint.host}:{endpoint.port}: {exc}", file=output)
        return False

    print(f"OK tcp: connected to {endpoint.host}:{endpoint.port}", file=output)
    return True


def _check_pymilvus(output) -> bool:
    print("\n[3/4] pymilvus import", file=output)
    try:
        import pymilvus
    except ImportError as exc:
        print(f"FAIL pymilvus: {exc}", file=output)
        print('Install with: pip install -e ".[milvus]"', file=output)
        return False

    print(f"OK pymilvus: {getattr(pymilvus, '__version__', 'unknown')}", file=output)
    return True


def _check_client(settings: RagSettings, endpoint: Endpoint, output) -> bool:
    print("\n[4/4] Milvus client", file=output)
    try:
        from pymilvus import MilvusClient

        kwargs = {
            "uri": endpoint.uri,
            "db_name": settings.milvus_db or "default",
            "timeout": settings.milvus_timeout,
        }
        if settings.milvus_token:
            kwargs["token"] = settings.milvus_token
        else:
            if settings.milvus_username:
                kwargs["user"] = settings.milvus_username
            if settings.milvus_password:
                kwargs["password"] = settings.milvus_password

        client = MilvusClient(**kwargs)
        try:
            databases = client.list_databases(timeout=settings.milvus_timeout)
            collections = client.list_collections(timeout=settings.milvus_timeout)
        finally:
            client.close()
    except Exception as exc:
        print(f"FAIL client: {type(exc).__name__}: {exc}", file=output)
        return False

    active_db = settings.milvus_db or "default"
    print(f"OK client: connected to database {active_db}", file=output)
    print(f"Databases: {', '.join(databases) if databases else 'none'}", file=output)
    print(f"Collections in {active_db}: {', '.join(collections) if collections else 'none'}", file=output)
    if active_db not in databases:
        print(f"WARN: configured database {active_db} was not returned by list_databases()", file=output)
    if settings.milvus_collection and settings.milvus_collection not in collections:
        print(f"WARN: configured collection {settings.milvus_collection} does not exist yet", file=output)
    return True


def _display(value: str) -> str:
    return value if value else "<empty>"


def _display_secret(value: str) -> str:
    return "<set>" if value else "<empty>"


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_project_env(project_root / ".env")
    settings = RagSettings.from_env()
    return check_milvus_connection(settings)


if __name__ == "__main__":
    raise SystemExit(main())
