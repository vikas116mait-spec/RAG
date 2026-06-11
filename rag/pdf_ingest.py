from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .chunking import Chunk, chunk_text
from .config import RagSettings
from .ocr_client import image_ocr

if TYPE_CHECKING:
    from fastapi import UploadFile


SOURCE_RE = re.compile(r"^(?P<name>.+)#page_index=(?P<page_index>\d+)#page=(?P<page_number>\d+)$")
LIGATURE_TRANSLATION = str.maketrans(
    {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
    }
)


@dataclass(frozen=True)
class PdfPage:
    page_index: int
    page_number: int
    text: str


@dataclass(frozen=True)
class PdfIngestResult:
    filename: str
    saved_path: str
    pages: int
    pages_with_text: int
    chunks: list[Chunk]
    extracted_pages: list[PdfPage]


@dataclass(frozen=True)
class SourceRef:
    name: str
    page_index: int | None
    page_number: int | None


async def save_upload(file: UploadFile, upload_dir: Path) -> Path:
    filename = _safe_filename(file.filename or "document.pdf")
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported")

    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / f"{uuid.uuid4().hex}-{filename}"
    data = await file.read()
    if not data:
        raise ValueError("Uploaded PDF is empty")
    saved_path.write_bytes(data)
    return saved_path


def ingest_pdf(
    pdf_path: Path,
    settings: RagSettings,
    chunk_size: int = 1200,
    overlap: int = 180,
    use_ocr: bool = False,
) -> PdfIngestResult:
    pages = extract_pdf_pages(pdf_path, settings=settings, use_ocr=use_ocr)
    chunks: list[Chunk] = []
    for page in pages:
        page_chunks = chunk_text(page.text, chunk_size=chunk_size, overlap=overlap)
        source = source_id(pdf_path.name, page.page_index, page.page_number)
        for chunk_index, text in enumerate(page_chunks):
            chunks.append(Chunk(doc_path=source, chunk_index=chunk_index, text=text))

    return PdfIngestResult(
        filename=pdf_path.name,
        saved_path=str(pdf_path),
        pages=len(pages),
        pages_with_text=sum(1 for page in pages if page.text.strip()),
        chunks=chunks,
        extracted_pages=pages,
    )


def extract_pdf_pages(pdf_path: Path, settings: RagSettings, use_ocr: bool = False) -> list[PdfPage]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires pypdf. Install requirements.txt.") from exc

    reader = PdfReader(str(pdf_path))
    pages: list[PdfPage] = []
    for page_index, page in enumerate(reader.pages):
        text = normalize_extracted_text(page.extract_text() or "")
        if not text and use_ocr:
            text = normalize_extracted_text(_ocr_pdf_page(pdf_path, page_index, settings))
        pages.append(
            PdfPage(
                page_index=page_index,
                page_number=page_index + 1,
                text=text,
            )
        )
    return pages


def source_id(filename: str, page_index: int, page_number: int) -> str:
    return f"{filename}#page_index={page_index}#page={page_number}"


def parse_source_ref(doc_path: str) -> SourceRef:
    match = SOURCE_RE.match(doc_path)
    if not match:
        return SourceRef(name=doc_path, page_index=None, page_number=None)
    return SourceRef(
        name=match.group("name"),
        page_index=int(match.group("page_index")),
        page_number=int(match.group("page_number")),
    )


def normalize_extracted_text(text: str) -> str:
    """Clean common PDF extraction artifacts before chunking or answering."""
    cleaned = text.translate(LIGATURE_TRANSLATION)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", cleaned)
    cleaned = re.sub(r"[ \t]*\n[ \t]*(?=\S)", " ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def _ocr_pdf_page(pdf_path: Path, page_index: int, settings: RagSettings) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("OCR fallback requires PyMuPDF. Install requirements.txt.") from exc

    with fitz.open(str(pdf_path)) as document:
        page = document.load_page(page_index)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image_bytes = pixmap.tobytes("png")
    return image_ocr(image_bytes, settings=settings).text.strip()


def _safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    return cleaned or "document.pdf"
