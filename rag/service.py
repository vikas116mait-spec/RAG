from __future__ import annotations

from dataclasses import replace
from io import StringIO
import json
import logging
import os
from pathlib import Path
import re

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .chunking import chunk_document
from .config import RagSettings, load_project_env
from .documents import iter_documents
from .extracted import build_extracted_payload, render_extracted_html
from .generation import GenerationError, GenerationTimeoutError, check_local_llm, generate_answer
from .milvus_check import check_milvus_connection
from .milvus_store import MilvusConfig, MilvusVectorStore
from .ocr_client import chat_with_ocr, check_ocr
from .pdf_ingest import ingest_pdf, normalize_extracted_text, parse_source_ref, save_upload
from .retrieval import is_sequence_query, select_answer_context
from .store import SearchResult
from .web_search import WebSearchError, search_web


load_project_env()
logger = logging.getLogger("rag.service")

app = FastAPI(
    title="Local RAG Service",
    version="0.1.0",
    description="Local RAG API backed by Milvus.",
)


class InitResponse(BaseModel):
    database: str
    collection: str
    uri: str


class IngestPathRequest(BaseModel):
    path: str = Field(default="examples/docs")
    reset: bool = Field(default=False)
    chunk_size: int = Field(default=1200, gt=0)
    overlap: int = Field(default=180, ge=0)


class IngestTextRequest(BaseModel):
    text: str = Field(min_length=1)
    doc_path: str = Field(default="inline")
    reset: bool = Field(default=False)
    chunk_size: int = Field(default=1200, gt=0)
    overlap: int = Field(default=180, ge=0)


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    database: str
    collection: str


class PdfUploadResponse(BaseModel):
    filename: str
    saved_path: str
    pages: int
    pages_with_text: int
    chunks: int
    database: str
    collection: str
    extracted_url: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0, le=50)


class ResultModel(BaseModel):
    id: str
    doc_path: str
    chunk_index: int
    text: str
    score: float
    source_name: str
    page_index: int | None = None
    page_number: int | None = None
    citation_number: int | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[ResultModel]


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0, le=50)
    generate: bool = Field(default=True)
    thinking: bool = Field(default=False)
    web_search: bool = Field(default=False)
    history: list[ChatTurn] = Field(default_factory=list, max_length=12)


class AskResponse(BaseModel):
    question: str
    answer: str | None
    generated: bool
    results: list[ResultModel]


class OcrChatRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=300, gt=0, le=4096)


class OcrChatResponse(BaseModel):
    model: str
    text: str


class LlmCheckResponse(BaseModel):
    ok: bool
    base_url: str | None = None
    model: str | None = None
    text: str | None = None
    detail: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = Path(__file__).resolve().parents[1] / "web" / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
def health() -> dict:
    settings = RagSettings.from_env()
    return {
        "status": "ok",
        "milvus_uri": _milvus_uri(settings),
        "database": settings.milvus_db,
        "collection": settings.milvus_collection,
    }


@app.get("/milvus/check")
def milvus_check() -> dict:
    settings = RagSettings.from_env()
    output = StringIO()
    exit_code = check_milvus_connection(settings, output=output)
    return {"ok": exit_code == 0, "exit_code": exit_code, "details": output.getvalue()}


@app.get("/ocr/check", response_model=OcrChatResponse)
def ocr_check() -> OcrChatResponse:
    settings = RagSettings.from_env()
    try:
        response = check_ocr(settings)
    except Exception as exc:
        logger.exception("OCR health check failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return OcrChatResponse(model=settings.ocr_model, text=response.text)


@app.get("/llm/check", response_model=LlmCheckResponse)
def llm_check() -> LlmCheckResponse:
    try:
        return LlmCheckResponse(**check_local_llm())
    except Exception as exc:
        logger.exception("LLM health check failed")
        settings = RagSettings.from_env()
        return LlmCheckResponse(
            ok=False,
            base_url=settings.llm_base_url,
            model=settings.llm_model or None,
            detail=str(exc),
        )


@app.post("/ocr/chat", response_model=OcrChatResponse)
def ocr_chat(request: OcrChatRequest) -> OcrChatResponse:
    settings = RagSettings.from_env()
    try:
        response = chat_with_ocr(
            request.prompt,
            settings=settings,
            max_tokens=request.max_tokens,
        )
    except Exception as exc:
        logger.exception("OCR chat failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return OcrChatResponse(model=settings.ocr_model, text=response.text)


@app.post("/collections/init", response_model=InitResponse)
def init_collection() -> InitResponse:
    settings = RagSettings.from_env()
    store = _open_store(settings, create_database=True)
    try:
        store.ensure_collection()
    except Exception as exc:
        logger.exception("Milvus collection init failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        store.close()

    return InitResponse(
        database=settings.milvus_db,
        collection=settings.milvus_collection,
        uri=_milvus_uri(settings),
    )


@app.get("/collections")
def collections() -> dict:
    settings = RagSettings.from_env()
    store = _open_store(settings)
    try:
        return {
            "database": settings.milvus_db,
            "collections": store.list_collections(),
        }
    except Exception as exc:
        logger.exception("Milvus collection listing failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        store.close()


@app.post("/ingest/path", response_model=IngestResponse)
def ingest_path(request: IngestPathRequest) -> IngestResponse:
    root = Path(request.path)
    if not root.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {request.path}")

    docs = iter_documents(root)
    if not docs:
        raise HTTPException(status_code=400, detail=f"No supported documents found under {request.path}")

    chunks = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc.path,
                doc.text,
                chunk_size=request.chunk_size,
                overlap=request.overlap,
            )
        )

    indexed = _add_chunks(chunks, reset=request.reset)
    settings = RagSettings.from_env()
    return IngestResponse(
        documents=len(docs),
        chunks=indexed,
        database=settings.milvus_db,
        collection=settings.milvus_collection,
    )


@app.post("/ingest/text", response_model=IngestResponse)
def ingest_text(request: IngestTextRequest) -> IngestResponse:
    chunks = chunk_document(
        request.doc_path,
        request.text,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )
    indexed = _add_chunks(chunks, reset=request.reset)
    settings = RagSettings.from_env()
    return IngestResponse(
        documents=1,
        chunks=indexed,
        database=settings.milvus_db,
        collection=settings.milvus_collection,
    )


@app.post("/pdf/upload", response_model=PdfUploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    reset: bool = Form(default=True),
    use_ocr: bool = Form(default=False),
    chunk_size: int = Form(default=1200),
    overlap: int = Form(default=180),
) -> PdfUploadResponse:
    if chunk_size <= 0:
        raise HTTPException(status_code=400, detail="chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be non-negative and smaller than chunk_size")

    settings = RagSettings.from_env()
    try:
        saved_path = await save_upload(file, Path(settings.upload_dir))
        result = ingest_pdf(
            saved_path,
            settings=settings,
            chunk_size=chunk_size,
            overlap=overlap,
            use_ocr=use_ocr,
        )
    except Exception as exc:
        logger.exception("PDF upload/index preparation failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not result.chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the PDF. Try enabling OCR or upload a text-layer PDF.",
        )

    indexed = _add_chunks(result.chunks, reset=reset)
    extraction_id = _extraction_id_from_saved_path(result.saved_path)
    extracted_payload = build_extracted_payload(
        filename=result.filename,
        saved_path=result.saved_path,
        database=settings.milvus_db,
        collection=settings.milvus_collection,
        pages=result.extracted_pages,
        chunks=result.chunks,
        indexed_chunks=indexed,
        chunk_size=chunk_size,
        overlap=overlap,
        use_ocr=use_ocr,
    )
    _write_extraction_payload(settings, extraction_id, extracted_payload)
    return PdfUploadResponse(
        filename=result.filename,
        saved_path=result.saved_path,
        pages=result.pages,
        pages_with_text=result.pages_with_text,
        chunks=indexed,
        database=settings.milvus_db,
        collection=settings.milvus_collection,
        extracted_url=f"/pdf/extracted/{extraction_id}",
    )


@app.get("/pdf/extracted/{extraction_id}", response_class=HTMLResponse)
def extracted_pdf_view(extraction_id: str) -> str:
    settings = RagSettings.from_env()
    payload = _read_extraction_payload(settings, extraction_id)
    return render_extracted_html(payload)


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    results = _search(request.query, request.top_k)
    return SearchResponse(query=request.query, results=[_result_model(result) for result in results])


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if request.generate:
        direct_answer = _direct_chat_answer(request.question, web_search=request.web_search)
        if direct_answer is not None:
            return AskResponse(
                question=request.question,
                answer=direct_answer,
                generated=True,
                results=[],
            )

    candidate_count = _answer_candidate_count(request.top_k) if request.generate else request.top_k
    retrieval_query = _retrieval_query(request.question, request.history)
    results = _search(retrieval_query, candidate_count)
    answer_results = (
        select_answer_context(
            retrieval_query,
            results,
            max_results=_answer_context_count(request.top_k, retrieval_query),
        )
        if request.generate
        else results
    )
    if request.generate:
        answer_results = _enrich_pdf_page_context(
            answer_results,
            RagSettings.from_env(),
            include_next_page=is_sequence_query(retrieval_query),
        )
        if request.web_search:
            answer_results = _merge_answer_sources(answer_results, _search_web_sources(retrieval_query))
    answer = None
    generated = False
    display_results: list[tuple[int | None, SearchResult]] = [(None, result) for result in answer_results]
    if request.generate:
        try:
            generated_answer = generate_answer(
                request.question,
                answer_results,
                history=[turn.model_dump() for turn in request.history],
                thinking=request.thinking,
                web_search=request.web_search,
            )
        except GenerationTimeoutError as exc:
            logger.warning("Answer generation timed out; falling back to retrieved evidence: %s", exc)
            generated_answer = None
        except GenerationError as exc:
            logger.warning("Answer generation failed; falling back to retrieved evidence: %s", exc)
            generated_answer = None
        except Exception:
            logger.exception("Answer generation failed; falling back")
            generated_answer = None
        if generated_answer is not None:
            answer = generated_answer.text
            generated = True
        else:
            answer = _fallback_answer(request.question, answer_results)
            generated = answer is not None
        answer = _add_insufficient_answer_suggestions(
            answer,
            answer_results,
            web_search=request.web_search,
        )
        answer, display_results = _compact_answer_evidence(answer, answer_results)

    return AskResponse(
        question=request.question,
        answer=answer,
        generated=generated,
        results=[_result_model(result, citation_number=citation_number) for citation_number, result in display_results],
    )


def _add_chunks(chunks, reset: bool = False) -> int:
    settings = RagSettings.from_env()
    store = _open_store(settings, create_database=True)
    try:
        if reset:
            store.clear()
        return store.add_chunks(chunks)
    except Exception as exc:
        logger.exception("Milvus chunk write failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        store.close()


def _search(query: str, top_k: int) -> list[SearchResult]:
    settings = RagSettings.from_env()
    store = _open_store(settings)
    try:
        if store.count_chunks() == 0:
            return []
        return store.search(query, top_k=top_k)
    except Exception as exc:
        logger.exception("Milvus search failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        store.close()


def _open_store(settings: RagSettings, create_database: bool = False) -> MilvusVectorStore:
    uri = _milvus_uri(settings)
    if not uri:
        raise HTTPException(status_code=500, detail="Set MILVUS_URI or MILVUS_HOST/MILVUS_PORT")

    return MilvusVectorStore(
        MilvusConfig(
            uri=uri,
            collection_name=settings.milvus_collection,
            token=settings.milvus_token,
            user=settings.milvus_username,
            password=settings.milvus_password,
            db_name=settings.milvus_db,
            bootstrap_db_name=settings.milvus_bootstrap_db,
            timeout=settings.milvus_timeout,
        ),
        create_database=create_database,
    )


def _milvus_uri(settings: RagSettings) -> str:
    if settings.milvus_uri:
        return settings.milvus_uri
    if settings.milvus_host:
        return f"http://{settings.milvus_host}:{settings.milvus_port}"
    return ""


def _extraction_id_from_saved_path(saved_path: str) -> str:
    extraction_id = Path(saved_path).stem
    if not _is_safe_extraction_id(extraction_id):
        raise HTTPException(status_code=500, detail="Could not create a safe extraction id")
    return extraction_id


def _write_extraction_payload(settings: RagSettings, extraction_id: str, payload: dict) -> None:
    path = _extraction_path(settings, extraction_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_extraction_payload(settings: RagSettings, extraction_id: str) -> dict:
    path = _extraction_path(settings, extraction_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Extracted PDF data not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _extraction_path(settings: RagSettings, extraction_id: str) -> Path:
    if not _is_safe_extraction_id(extraction_id):
        raise HTTPException(status_code=400, detail="Invalid extraction id")
    return Path(settings.upload_dir) / "extracted" / f"{extraction_id}.json"


def _is_safe_extraction_id(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._-]+", value)) and ".." not in value


def _answer_candidate_count(requested_top_k: int) -> int:
    default = max(requested_top_k, 20)
    return max(requested_top_k, min(50, _env_int("RAG_ANSWER_CANDIDATES", default)))


def _answer_context_count(requested_top_k: int, query: str = "") -> int:
    configured = _env_int("RAG_ANSWER_CONTEXT_RESULTS", 4)
    if is_sequence_query(query):
        sequence_configured = _env_int("RAG_SEQUENCE_CONTEXT_RESULTS", max(8, configured))
        return max(1, min(12, sequence_configured))
    return max(1, min(8, requested_top_k, configured))


def _retrieval_query(question: str, history: list[ChatTurn]) -> str:
    previous_question = _last_user_question(history)
    if not previous_question or not _looks_like_follow_up(question):
        return question
    return f"{previous_question}\nFollow-up question: {question}"


def _last_user_question(history: list[ChatTurn]) -> str:
    for turn in reversed(history):
        if turn.role == "user":
            return turn.content.strip()
    return ""


def _looks_like_follow_up(question: str) -> bool:
    lowered = question.strip().lower()
    starters = (
        "and ",
        "also",
        "what about",
        "how about",
        "why",
        "what does that",
        "what is that",
        "explain that",
        "tell me more",
        "more detail",
        "compare that",
    )
    if lowered.startswith(starters):
        return True
    meaningful_words = [
        word
        for word in re.findall(r"[a-zA-Z0-9_]+", lowered)
        if word not in {"the", "a", "an", "it", "that", "this", "they", "them", "those", "these"}
    ]
    return len(meaningful_words) <= 5 and any(
        token in lowered.split()
        for token in ("it", "that", "this", "they", "them", "those", "these")
    )


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _result_model(result: SearchResult, citation_number: int | None = None) -> ResultModel:
    source = parse_source_ref(result.doc_path)
    source_name = _web_source_title(result) if _is_web_source(result) else source.name
    text = normalize_extracted_text(result.text) if source.page_index is not None else result.text
    return ResultModel(
        id=result.id,
        doc_path=result.doc_path,
        chunk_index=result.chunk_index,
        text=text,
        score=result.score,
        source_name=source_name,
        page_index=source.page_index,
        page_number=source.page_number,
        citation_number=citation_number,
    )


def _is_web_source(result: SearchResult) -> bool:
    return result.doc_path.startswith(("http://", "https://"))


def _web_source_title(result: SearchResult) -> str:
    title_match = re.search(r"^Title:\s*(.+)$", result.text, re.MULTILINE)
    if title_match:
        return title_match.group(1).strip()
    return result.doc_path


def _enrich_pdf_page_context(
    results: list[SearchResult],
    settings: RagSettings,
    include_next_page: bool = False,
) -> list[SearchResult]:
    """Use full extracted PDF page text once retrieval has identified the right page."""
    if not results:
        return []

    payload_cache: dict[str, dict | None] = {}
    enriched: list[SearchResult] = []
    for result in results:
        source = parse_source_ref(result.doc_path)
        if source.page_index is None:
            enriched.append(result)
            continue

        extraction_id = Path(source.name).stem
        if extraction_id not in payload_cache:
            payload_cache[extraction_id] = _try_read_extraction_payload(settings, extraction_id)
        payload = payload_cache[extraction_id]
        page_text = normalize_extracted_text(
            _page_text_from_payload(payload, source.page_index, include_next_page=include_next_page)
        )
        if page_text and len(page_text) > len(result.text.strip()):
            enriched.append(replace(result, text=page_text))
        else:
            enriched.append(result)
    return enriched


def _try_read_extraction_payload(settings: RagSettings, extraction_id: str) -> dict | None:
    try:
        return _read_extraction_payload(settings, extraction_id)
    except Exception:
        logger.debug("No extracted page payload available for %s", extraction_id)
        return None


def _page_text_from_payload(payload: dict | None, page_index: int, include_next_page: bool = False) -> str:
    if not payload:
        return ""
    pages_by_index = {
        int(page.get("page_index", -1)): str(page.get("text") or "").strip()
        for page in payload.get("pages") or []
    }
    page_indexes = [page_index]
    if include_next_page:
        page_indexes.append(page_index + 1)
    return "\n\n".join(pages_by_index[index] for index in page_indexes if pages_by_index.get(index)).strip()


def _compact_answer_evidence(
    answer: str | None,
    results: list[SearchResult],
) -> tuple[str | None, list[tuple[int | None, SearchResult]]]:
    """Return only the evidence actually used by the generated answer."""
    if not answer or not results:
        return answer, []
    if "could not find enough supporting evidence" in answer.lower():
        return answer, []

    max_sources = max(1, min(8, _env_int("RAG_DISPLAY_SOURCES", 3)))
    cited_numbers = _cited_source_numbers(answer, source_count=len(results))
    if cited_numbers:
        kept_numbers = cited_numbers[:max_sources]
        citation_map = {old_number: new_number for new_number, old_number in enumerate(kept_numbers, start=1)}
        compacted_answer = _rebase_answer_citations(answer, citation_map)
        compacted_results = [
            (citation_map[old_number], results[old_number - 1])
            for old_number in kept_numbers
        ]
        return compacted_answer, compacted_results

    fallback_count = min(max_sources, 2, len(results))
    return answer, [
        (index, result)
        for index, result in enumerate(results[:fallback_count], start=1)
    ]


def _add_insufficient_answer_suggestions(
    answer: str | None,
    results: list[SearchResult],
    web_search: bool = False,
) -> str | None:
    if not answer:
        return answer
    lowered = answer.lower()
    if "could not find enough supporting evidence" not in lowered or "try asking:" in lowered:
        return answer

    suggestions = _suggested_questions(results)
    if not suggestions:
        return answer

    bullets = "\n".join(f"- {suggestion}" for suggestion in suggestions)
    web_hint = (
        ""
        if web_search
        else "\n\nIf your question is outside the PDF, turn on Web search mode and ask it again."
    )
    return f"{answer.rstrip()}\n\nTry asking:\n{bullets}{web_hint}"


def _direct_chat_answer(question: str, web_search: bool = False) -> str | None:
    normalized = _normalize_chat_question(question)
    if not normalized:
        return None

    if _is_greeting(normalized):
        return _with_starter_suggestions(
            "Hi! I am ready to help with the indexed PDF"
            + (" and web search." if web_search else ".")
        )

    if _is_thanks(normalized):
        return _with_starter_suggestions(
            "You're welcome. I can keep helping with the indexed PDF"
            + (" and web search." if web_search else ".")
        )

    if _is_capability_prompt(normalized):
        web_text = " I can also use web search when that mode is enabled." if web_search else ""
        return _with_starter_suggestions(
            "I can answer questions from the indexed PDF, summarize it, explain sections, "
            "and point you to page-specific evidence." + web_text
        )

    return None


def _normalize_chat_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower())


def _is_greeting(normalized: str) -> bool:
    compact = re.sub(r"[^a-z ]", "", normalized).strip()
    if compact in {"hi", "hello", "hey", "hey there", "hi there", "hello there", "namaste"}:
        return True
    if compact in {"good morning", "good afternoon", "good evening"}:
        return True
    words = compact.split()
    return len(words) <= 3 and bool(words) and words[0] in {"hi", "hello", "hey", "namaste"}


def _is_thanks(normalized: str) -> bool:
    compact = re.sub(r"[^a-z ]", "", normalized).strip()
    return compact in {"thanks", "thank you", "thankyou", "thx", "ty", "ok thanks", "okay thanks"}


def _is_capability_prompt(normalized: str) -> bool:
    compact = re.sub(r"[^a-z0-9 ]", "", normalized).strip()
    if compact in {"help", "start", "what can you do", "what should i ask", "suggest questions"}:
        return True
    patterns = (
        r"^how (do|can) i (use|start)",
        r"^what (questions|question) (can|should) i ask",
        r"^give me (questions|suggestions|prompts)",
        r"^suggest (some )?(questions|prompts)",
    )
    return any(re.search(pattern, compact) for pattern in patterns)


def _with_starter_suggestions(intro: str) -> str:
    bullets = "\n".join(f"- {suggestion}" for suggestion in _starter_question_suggestions())
    return f"{intro}\n\nTry asking:\n{bullets}"


def _starter_question_suggestions() -> list[str]:
    return [
        "Summarize the indexed PDF.",
        "What are the main topics covered in the PDF?",
        "What does the PDF say about a specific term or section title?",
    ]


def _search_web_sources(query: str) -> list[SearchResult]:
    try:
        return search_web(
            query,
            limit=max(1, min(8, _env_int("RAG_WEB_SEARCH_RESULTS", 4))),
            timeout=max(1.0, min(20.0, _env_float("RAG_WEB_SEARCH_TIMEOUT", 8.0))),
        )
    except WebSearchError as exc:
        logger.warning("Web search failed: %s", exc)
        return []


def _merge_answer_sources(
    pdf_results: list[SearchResult],
    web_results: list[SearchResult],
) -> list[SearchResult]:
    if not web_results:
        return pdf_results
    if not pdf_results:
        return web_results
    return pdf_results + web_results


def _suggested_questions(results: list[SearchResult]) -> list[str]:
    if not results:
        return _starter_question_suggestions()

    source = parse_source_ref(results[0].doc_path)
    source_name = source.name or "the indexed PDF"
    suggestions = [
        f"Summarize {source_name}.",
    ]
    if source.page_number is not None:
        suggestions.append(f"What are the key points on page {source.page_number}?")
    else:
        suggestions.append("What are the main topics covered in the PDF?")

    topic = _suggestion_topic(results)
    if topic:
        suggestions.append(f"What does the PDF say about {topic}?")

    return _unique_suggestions(suggestions)[:3]


def _suggestion_topic(results: list[SearchResult]) -> str:
    for result in results[:3]:
        for line in result.text.splitlines():
            topic = _clean_suggestion_topic(line)
            if topic:
                return topic

    words: list[str] = []
    stopwords = {
        "about",
        "after",
        "also",
        "because",
        "before",
        "between",
        "from",
        "have",
        "into",
        "model",
        "models",
        "that",
        "their",
        "there",
        "these",
        "this",
        "using",
        "with",
    }
    for word in re.findall(r"[A-Za-z][A-Za-z-]{3,}", " ".join(result.text for result in results[:2])):
        lowered = word.lower()
        if lowered in stopwords or lowered in words:
            continue
        words.append(lowered)
        if len(words) == 3:
            break
    return " ".join(words)


def _clean_suggestion_topic(line: str) -> str:
    cleaned = re.sub(r"^\s*(?:[-*•]|\d+(?:\.\d+)*[.)]?)\s*", "", line).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not 8 <= len(cleaned) <= 90:
        return ""
    if not re.search(r"[A-Za-z]", cleaned):
        return ""
    if cleaned.endswith((".", ",", ";", ":")) and len(cleaned.split()) > 8:
        return ""
    lowered = cleaned.lower()
    if lowered.startswith(("http", "page ", "chapter ")):
        return ""
    return cleaned.rstrip(".:")


def _unique_suggestions(suggestions: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for suggestion in suggestions:
        key = suggestion.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(suggestion)
    return unique


def _cited_source_numbers(answer: str, source_count: int) -> list[int]:
    seen: set[int] = set()
    numbers: list[int] = []
    for match in re.finditer(r"\[([0-9,\s]+)\]", answer):
        for raw_number in match.group(1).split(","):
            raw_number = raw_number.strip()
            if not raw_number:
                continue
            number = int(raw_number)
            if 1 <= number <= source_count and number not in seen:
                seen.add(number)
                numbers.append(number)
    return numbers


def _rebase_answer_citations(answer: str, citation_map: dict[int, int]) -> str:
    def replace(match: re.Match[str]) -> str:
        rebased: list[str] = []
        for raw_number in match.group(1).split(","):
            raw_number = raw_number.strip()
            if not raw_number:
                continue
            mapped = citation_map.get(int(raw_number))
            if mapped is not None:
                rebased.append(str(mapped))
        if not rebased:
            return ""
        return "[" + ", ".join(rebased) + "]"

    cleaned = re.sub(r"\[([0-9,\s]+)\]", replace, answer)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def _fallback_answer(question: str, results: list[SearchResult]) -> str | None:
    if not results:
        return None

    settings = RagSettings.from_env()
    context_blocks = []
    for index, result in enumerate(results, start=1):
        source = parse_source_ref(result.doc_path)
        page = f"page {source.page_number}" if source.page_number is not None else result.doc_path
        context_blocks.append(f"[{index}] {source.name}, {page}\n{result.text}")
    prompt = (
        "Answer the question using only the context below. "
        "Cite sources with bracket numbers like [1]. If the context is insufficient, say so.\n\n"
        f"Question: {question}\n\nContext:\n" + "\n\n".join(context_blocks)
    )
    try:
        return chat_with_ocr(prompt, settings=settings, max_tokens=500).text
    except Exception:
        logger.exception("Fallback OCR answer generation failed")
        sources = []
        for index, result in enumerate(results[:3], start=1):
            source = parse_source_ref(result.doc_path)
            location = f"page {source.page_number}" if source.page_number is not None else source.name
            sources.append(f"[{index}] {location}: {result.text[:300].strip()}")
        return "\n\n".join(sources)
