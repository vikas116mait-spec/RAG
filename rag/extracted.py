from __future__ import annotations

from datetime import datetime, timezone
from html import escape

from .chunking import Chunk
from .pdf_ingest import PdfPage, parse_source_ref


def build_extracted_payload(
    *,
    filename: str,
    saved_path: str,
    database: str,
    collection: str,
    pages: list[PdfPage],
    chunks: list[Chunk],
    indexed_chunks: int,
    chunk_size: int,
    overlap: int,
    use_ocr: bool,
) -> dict:
    chunks_by_page: dict[int, list[dict]] = {}
    for chunk in chunks:
        source = parse_source_ref(chunk.doc_path)
        page_index = source.page_index if source.page_index is not None else -1
        chunks_by_page.setdefault(page_index, []).append(
            {
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
        )

    return {
        "filename": filename,
        "saved_path": saved_path,
        "database": database,
        "collection": collection,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "page_count": len(pages),
        "pages_with_text": sum(1 for page in pages if page.text.strip()),
        "chunk_count": indexed_chunks,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "use_ocr": use_ocr,
        "pages": [
            {
                "page_index": page.page_index,
                "page_number": page.page_number,
                "text": page.text,
                "chunks": chunks_by_page.get(page.page_index, []),
            }
            for page in pages
        ],
    }


def render_extracted_html(payload: dict) -> str:
    filename = escape(str(payload.get("filename") or "Extracted PDF data"))
    page_count = int(payload.get("page_count") or 0)
    pages_with_text = int(payload.get("pages_with_text") or 0)
    chunk_count = int(payload.get("chunk_count") or 0)
    database = escape(str(payload.get("database") or ""))
    collection = escape(str(payload.get("collection") or ""))

    page_sections = "\n".join(_render_page(page) for page in payload.get("pages") or [])
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Extracted PDF Data - {filename}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f1114;
      --surface: #171b20;
      --surface-2: #11161a;
      --line: #343d48;
      --text: #f4f7fa;
      --muted: #aab4c0;
      --green: #17c784;
      --cyan: #43c7e8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: #12161a;
      border-bottom: 1px solid var(--line);
      padding: 18px 24px;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 22px;
      display: grid;
      gap: 16px;
    }}
    h1 {{
      margin: 0 0 5px;
      font-size: 22px;
      line-height: 1.2;
    }}
    h2 {{
      margin: 0;
      font-size: 17px;
    }}
    .meta {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }}
    .stat,
    .page {{
      border: 1px solid var(--line);
      background: var(--surface);
      border-radius: 8px;
    }}
    .stat {{
      padding: 13px;
      min-width: 0;
    }}
    .stat strong {{
      display: block;
      font-size: 20px;
      line-height: 1.1;
    }}
    .stat span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-top: 5px;
    }}
    .page {{
      overflow: hidden;
    }}
    .page-head {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }}
    .badge {{
      background: var(--cyan);
      color: #06130d;
      border-radius: 999px;
      padding: 4px 8px;
      font-size: 12px;
      font-weight: 800;
      white-space: nowrap;
    }}
    .page-body {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(280px, 38%);
      gap: 0;
    }}
    .text-block,
    .chunks {{
      padding: 16px;
      min-width: 0;
    }}
    .chunks {{
      border-left: 1px solid var(--line);
      background: var(--surface-2);
      display: grid;
      gap: 10px;
      align-content: start;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      color: #d9e0e7;
      line-height: 1.55;
      font: 14px/1.55 ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    }}
    .empty {{
      color: var(--muted);
      font-style: italic;
    }}
    .chunk {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 11px;
      background: #101317;
    }}
    .chunk-title {{
      color: var(--green);
      font-size: 12px;
      font-weight: 800;
      margin-bottom: 7px;
    }}
    @media (max-width: 820px) {{
      header {{ padding: 16px; }}
      main {{ padding: 16px; }}
      .stats {{ grid-template-columns: 1fr 1fr; }}
      .page-body {{ grid-template-columns: 1fr; }}
      .chunks {{ border-left: 0; border-top: 1px solid var(--line); }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>{filename}</h1>
    <div class="meta">Extracted PDF data from {database}/{collection}</div>
  </header>
  <main>
    <section class="stats" aria-label="Extraction summary">
      <div class="stat"><strong>{page_count}</strong><span>Pages</span></div>
      <div class="stat"><strong>{pages_with_text}</strong><span>Pages with text</span></div>
      <div class="stat"><strong>{chunk_count}</strong><span>Chunks indexed</span></div>
      <div class="stat"><strong>{escape(str(payload.get("chunk_size") or ""))}</strong><span>Chunk size</span></div>
    </section>
    {page_sections}
  </main>
</body>
</html>"""


def _render_page(page: dict) -> str:
    page_number = escape(str(page.get("page_number") or "?"))
    page_index = escape(str(page.get("page_index") if page.get("page_index") is not None else "?"))
    text = str(page.get("text") or "")
    chunks = page.get("chunks") or []
    text_html = f"<pre>{escape(text)}</pre>" if text.strip() else '<div class="empty">No text extracted from this page.</div>'
    chunk_html = "\n".join(_render_chunk(chunk) for chunk in chunks) or '<div class="empty">No chunks created for this page.</div>'
    return f"""<section class="page">
  <div class="page-head">
    <h2>Page {page_number}</h2>
    <span class="badge">PageIndex {page_index}</span>
  </div>
  <div class="page-body">
    <div class="text-block">{text_html}</div>
    <aside class="chunks" aria-label="Chunks for page {page_number}">
      {chunk_html}
    </aside>
  </div>
</section>"""


def _render_chunk(chunk: dict) -> str:
    chunk_index = escape(str(chunk.get("chunk_index") if chunk.get("chunk_index") is not None else "?"))
    text = escape(str(chunk.get("text") or ""))
    return f"""<div class="chunk">
  <div class="chunk-title">Chunk {chunk_index}</div>
  <pre>{text}</pre>
</div>"""
