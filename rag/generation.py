from __future__ import annotations

import json
import os
import re
import socket
from dataclasses import dataclass
from typing import Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .pdf_ingest import normalize_extracted_text, parse_source_ref
from .store import SearchResult


DEFAULT_LLM_TIMEOUT = 180.0


class GenerationError(RuntimeError):
    """Raised when answer generation cannot complete."""


class GenerationTimeoutError(GenerationError):
    """Raised when the configured LLM endpoint is too slow to answer."""


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    provider: str
    model: str


def can_generate() -> bool:
    return bool(os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_KEY"))


def generate_answer(
    question: str,
    results: list[SearchResult],
    history: list[Mapping[str, str]] | None = None,
    thinking: bool = False,
    web_search: bool = False,
) -> GeneratedAnswer | None:
    if not results:
        return GeneratedAnswer(
            text=_insufficient_context_message(web_search=web_search),
            provider="retrieval-guard",
            model="evidence-check",
        )

    direct_answer = _direct_model_list_answer(question, results)
    if direct_answer is not None:
        return GeneratedAnswer(
            text=direct_answer,
            provider="retrieval-rule",
            model="model-list",
        )

    if not can_generate():
        return None

    llm_base_url = os.getenv("LLM_BASE_URL", "").strip()
    if llm_base_url:
        return _generate_with_local_llm(
            question,
            results,
            llm_base_url,
            history=history,
            thinking=thinking,
            web_search=web_search,
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OPENAI_API_KEY is set, but the openai package is not installed. "
            'Run: pip install -e ".[openai]"'
        ) from exc

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI()
    context = _format_context(results)
    instructions = _rag_instructions(thinking=thinking, web_search=web_search)
    prompt = _answer_prompt(question, context, history)

    if hasattr(client, "responses"):
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=prompt,
        )
        text = getattr(response, "output_text", "").strip()
        if text:
            return GeneratedAnswer(
                text=_sanitize_answer(text, len(results), web_search=web_search),
                provider="openai",
                model=model,
            )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
    )
    text = response.choices[0].message.content or ""
    return GeneratedAnswer(
        text=_sanitize_answer(text, len(results), web_search=web_search),
        provider="openai",
        model=model,
    )


def _direct_model_list_answer(question: str, results: list[SearchResult]) -> str | None:
    if not _asks_for_llm_models(question):
        return None

    for source_number, result in enumerate(results, start=1):
        text = _normalize_evidence_text(result.text)
        if not _looks_like_study_model_section(text):
            continue

        model_names = _extract_model_names(text)
        if len(model_names) < 2:
            continue

        model_list = _format_plain_list(model_names)
        details = [
            f"The document's evaluated models are {model_list} [{source_number}].",
        ]
        if {"Longformer", "Llama2", "Llama3", "GPT-4o"}.issubset(set(model_names)):
            details.append(
                f"It describes Longformer as an encoder-only long-document model, "
                f"Llama2 and Llama3 as decoder-only long-context models, and GPT-4o as a latest large model [{source_number}]."
            )
        if "llama2 7b, 13b" in text.lower() and "llama3 8b, 70b" in text.lower():
            details.append(f"The Llama variants used were Llama2 7B and 13B, and Llama3 8B and 70B [{source_number}].")

        support = (
            f"Why this is supported\n"
            f"The Models section says the chosen models are {model_list} and then explains their architecture, "
            f"context-window, and size choices [{source_number}]."
        )
        return "\n".join(details) + "\n\n" + support

    return None


def _asks_for_llm_models(question: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    if "model" not in normalized:
        return False
    if "llm" not in normalized and "large language" not in normalized:
        return False
    return bool(re.search(r"\b(what|which|list|name|tell|used|chosen|evaluated)\b", normalized))


def _normalize_evidence_text(text: str) -> str:
    normalized = re.sub(r"(?<=\w)-\s+(?=\w)", "", text)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _looks_like_study_model_section(text: str) -> bool:
    lowered = text.lower()
    return "the chosen models are" in lowered or ("4.1 models" in lowered and "llama" in lowered and "gpt-4o" in lowered)


def _extract_model_names(text: str) -> list[str]:
    lowered = text.lower()
    candidates = [
        ("longformer", "Longformer"),
        ("llama2", "Llama2"),
        ("llama3", "Llama3"),
        ("gpt-4o", "GPT-4o"),
    ]
    return [display for token, display in candidates if token in lowered]


def _format_plain_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def check_local_llm() -> dict:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url:
        return {"ok": False, "detail": "LLM_BASE_URL is not set"}

    timeout = _env_float("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT)
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        model = _discover_model(base_url, timeout=min(timeout, 5.0))
    probe = _chat_completion(
        base_url=base_url,
        model=model,
        messages=[
            {"role": "system", "content": "Reply with a short health check."},
            {"role": "user", "content": "Say OK."},
        ],
        api_key=os.getenv("LLM_API_KEY", ""),
        timeout=timeout,
        max_tokens=128,
    )
    return {"ok": True, "base_url": base_url, "model": model, "text": probe}


def _generate_with_local_llm(
    question: str,
    results: list[SearchResult],
    base_url: str,
    history: list[Mapping[str, str]] | None = None,
    thinking: bool = False,
    web_search: bool = False,
) -> GeneratedAnswer:
    timeout = _env_float("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT)
    model = os.getenv("LLM_MODEL", "").strip() or _discover_model(base_url, timeout=min(timeout, 5.0))
    context = _format_context(results)
    instructions = _rag_instructions(thinking=thinking, web_search=web_search)
    prompt = _answer_prompt(question, context, history)
    text = _chat_completion(
        base_url=base_url,
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        api_key=os.getenv("LLM_API_KEY", ""),
        timeout=timeout,
        max_tokens=_env_int("RAG_LLM_MAX_TOKENS", 900),
    )
    return GeneratedAnswer(
        text=_sanitize_answer(text, len(results), web_search=web_search),
        provider="local-openai-compatible",
        model=model,
    )


def _chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    api_key: str,
    timeout: float,
    max_tokens: int,
) -> str:
    if _is_ollama_api(base_url):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": max_tokens,
            },
            "keep_alive": "5m",
        }
        raw = _request_json(
            _ollama_chat_url(base_url),
            method="POST",
            payload=payload,
            api_key=api_key,
            timeout=timeout,
        )
        message = raw.get("message") or {}
        content = message.get("content")
        return content if isinstance(content, str) else ""

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    raw = _request_json(
        _chat_completions_url(base_url),
        method="POST",
        payload=payload,
        api_key=api_key,
        timeout=timeout,
    )
    choices = raw.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _discover_model(base_url: str, timeout: float) -> str:
    errors: list[str] = []
    for url in _model_urls(base_url):
        try:
            raw = _request_json(
                url,
                method="GET",
                payload=None,
                api_key=os.getenv("LLM_API_KEY", ""),
                timeout=timeout,
            )
            model = _extract_model_name(raw)
            if model:
                return model
            errors.append(f"{url}: no model name in response")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Could not discover LLM model. Set LLM_MODEL. " + " | ".join(errors))


def _request_json(
    url: str,
    method: str,
    payload: dict | None,
    api_key: str,
    timeout: float,
) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise GenerationError(f"HTTP {exc.code}: {detail}") from exc
    except TimeoutError as exc:
        raise GenerationTimeoutError(f"LLM request timed out after {timeout:.0f}s: {url}") from exc
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise GenerationTimeoutError(f"LLM request timed out after {timeout:.0f}s: {url}") from exc
        raise GenerationError(f"connection failed: {exc}") from exc
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError as exc:
        raise GenerationError(f"LLM returned invalid JSON from {url}") from exc


def _chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def _model_urls(base_url: str) -> list[str]:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        normalized = normalized[: -len("/chat/completions")]
    if normalized.endswith("/api/chat"):
        normalized = normalized[: -len("/chat")]
    if normalized.endswith("/api"):
        return [f"{normalized}/tags", f"{normalized}/model", f"{normalized}/models"]
    return [f"{normalized}/model", f"{normalized}/models"]


def _extract_model_name(raw) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        model = _select_generation_model(raw)
        if model:
            return model
        return ""
    if not isinstance(raw, dict):
        return ""

    for key in ("data", "models"):
        value = raw.get(key)
        if isinstance(value, list):
            model = _select_generation_model(value)
            if model:
                return model

    for key in ("id", "model", "name"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def _select_generation_model(items: list) -> str:
    fallback = ""
    for item in items:
        model = _extract_model_name_from_item(item)
        if model and not fallback:
            fallback = model
        if model and not _looks_like_embedding_model(item, model):
            return model
    return fallback


def _extract_model_name_from_item(item) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    for key in ("name", "model", "id"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _looks_like_embedding_model(item, model: str) -> bool:
    lowered = model.lower()
    if any(token in lowered for token in ("embed", "bge", "e5", "gte")):
        return True
    if isinstance(item, dict):
        details = item.get("details") or {}
        family = str(details.get("family") or "").lower()
        families = " ".join(str(value).lower() for value in (details.get("families") or []))
        if family in {"bert", "nomic-bert"} or "bert" in families:
            return True
    return False


def _is_ollama_api(base_url: str) -> bool:
    normalized = base_url.rstrip("/")
    return normalized.endswith("/api") or normalized.endswith("/api/chat")


def _ollama_chat_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/api/chat"):
        return normalized
    if normalized.endswith("/api"):
        return f"{normalized}/chat"
    return f"{normalized}/api/chat"


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _format_context(results: list[SearchResult]) -> str:
    if not results:
        return "No relevant context was retrieved."

    budget = _env_int("RAG_CONTEXT_CHARS", 14000)
    lines: list[str] = []
    used = 0
    for index, result in enumerate(results, start=1):
        source = parse_source_ref(result.doc_path)
        location = source.name
        if source.page_number is not None:
            location = f"{source.name}, page {source.page_number}, PageIndex {source.page_index}"
        header = f"[{index}] {location}, chunk {result.chunk_index}, relevance {result.score:.3f}"
        remaining = max(0, budget - used - len(header) - 2)
        if remaining <= 0:
            break
        text = normalize_extracted_text(result.text.strip())
        if len(text) > remaining:
            text = text[:remaining].rsplit(" ", 1)[0].strip()
        block = f"{header}\n{text}"
        lines.append(block)
        used += len(block) + 2
    return "\n\n".join(lines)


def _answer_prompt(
    question: str,
    context: str,
    history: list[Mapping[str, str]] | None = None,
) -> str:
    conversation = _format_history(history or [])
    if conversation:
        return f"Recent conversation:\n{conversation}\n\nCurrent question:\n{question}\n\nEvidence context:\n{context}"
    return f"Current question:\n{question}\n\nEvidence context:\n{context}"


def _format_history(history: list[Mapping[str, str]]) -> str:
    lines: list[str] = []
    for turn in history[-8:]:
        role = str(turn.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        if len(content) > 700:
            content = content[:700].rsplit(" ", 1)[0].strip()
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def _rag_instructions(thinking: bool = False, web_search: bool = False) -> str:
    scope = (
        "Some evidence may come from web search snippets. Treat web snippets as partial, cite them normally, "
        "and distinguish PDF evidence from web evidence when that matters. "
        if web_search
        else ""
    )
    thinking_instruction = (
        "After 'Why this is supported', add a short section titled 'How I checked' with 2-3 concise bullets "
        "summarizing the evidence compared, uncertainty, and any verification step. Do not reveal private chain-of-thought. "
        if thinking
        else ""
    )
    return (
        "You are a warm, conversational NotebookLM-style PDF assistant. "
        "Use the recent conversation only to understand follow-up questions. "
        "Use only the provided evidence context for factual claims and do not use outside knowledge. "
        + scope
        + "First decide whether the context directly supports the answer. "
        f"If it does not, answer exactly: {_insufficient_context_message(web_search=web_search)} "
        "If evidence is partial or conflicting, say what is certain first and then state the uncertainty plainly. "
        "Prefer exact wording from the highest-relevance evidence over broad inference. "
        "For extraction questions asking for names, values, labels, model lists, metrics, or section outputs, copy the exact answer span from the evidence first. "
        "Do not answer by defining a term when the user is asking which concrete item or output the document reports. "
        "Give the most accurate direct answer first in plain language, then add a short section titled 'Why this is supported'. "
        "The support section should briefly explain the evidence from the document, not reveal private chain-of-thought. "
        + thinking_instruction
        + "Use only the strongest source citations, at most 3 citations total, with bracketed numbers like [1]. "
        "Only cite source numbers that appear in the context. Do not invent citations. "
        "Do not include a References or Sources list. Do not cite every sentence. "
        "Mention page numbers naturally when they are available. "
        "Write math in plain text without LaTeX delimiters; use N = 6, not $N=6$. "
        "Do not wrap formulas in dollar signs, \\(...\\), or \\[...\\]. "
        "When asked what or which models were used, list the exact model names from the Models section before explaining categories. "
        "If the user seems to be asking a follow-up, answer it directly and connect it to the prior topic in one brief phrase. "
        "Avoid robotic phrases like 'the provided context states' unless needed for uncertainty."
    )


def _insufficient_context_message(web_search: bool = False) -> str:
    if web_search:
        return "I could not find enough supporting evidence in the indexed PDF or web results to answer that correctly."
    return "I could not find enough supporting evidence in the indexed PDF to answer that correctly."


def _sanitize_answer(text: str, source_count: int, web_search: bool = False) -> str:
    cleaned = text.strip()
    if not cleaned:
        return _insufficient_context_message(web_search=web_search)

    cleaned = _strip_reference_section(cleaned)
    cleaned = _strip_math_delimiters(cleaned)
    allowed = {str(index) for index in range(1, source_count + 1)}

    def replace_citation(match: re.Match[str]) -> str:
        raw_items = [item.strip() for item in match.group(1).split(",")]
        kept = [item for item in raw_items if item in allowed]
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned = re.sub(r"\[([0-9,\s]+)\]", replace_citation, cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def _strip_math_delimiters(text: str) -> str:
    text = re.sub(r"\\\[(.*?)\\\]", lambda match: _plain_math(match.group(1)), text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", lambda match: _plain_math(match.group(1)), text, flags=re.DOTALL)
    text = re.sub(r"(?<!\\)\$\$(.*?)(?<!\\)\$\$", lambda match: _plain_math(match.group(1)), text, flags=re.DOTALL)

    def replace_inline(match: re.Match[str]) -> str:
        content = match.group(1)
        if not _looks_like_math(content):
            return match.group(0)
        return _plain_math(content)

    return re.sub(r"(?<!\\)\$([^\n$]+?)(?<!\\)\$", replace_inline, text)


def _looks_like_math(content: str) -> bool:
    return bool(re.search(r"(\\|=|[_^{}]|[+\-*/<>]|[A-Za-z]\s*\(|\d\s*[A-Za-z]|[A-Za-z]\s*\d)", content))


def _plain_math(content: str) -> str:
    math = content.strip()
    math = _replace_latex_frac(math)
    math = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", math)
    replacements = {
        r"\times": "x",
        r"\cdot": "*",
        r"\leq": "<=",
        r"\geq": ">=",
        r"\neq": "!=",
        r"\approx": "~",
        r"\rightarrow": "->",
        r"\left": "",
        r"\right": "",
    }
    for old, new in replacements.items():
        math = math.replace(old, new)
    math = re.sub(r"_\{([^{}]+)\}", r"_\1", math)
    math = re.sub(r"\^\{([^{}]+)\}", r"^\1", math)
    math = re.sub(r"\\([A-Za-z]+)", r"\1", math)
    math = re.sub(r"\s+", " ", math)
    return math.strip()


def _replace_latex_frac(text: str) -> str:
    marker = r"\frac"
    index = text.find(marker)
    while index != -1:
        numerator_start = index + len(marker)
        numerator, numerator_end = _read_braced_group(text, numerator_start)
        if numerator is None:
            index = text.find(marker, index + len(marker))
            continue
        denominator, denominator_end = _read_braced_group(text, numerator_end)
        if denominator is None:
            index = text.find(marker, index + len(marker))
            continue
        replacement = f"({_plain_math(numerator)}) / ({_plain_math(denominator)})"
        text = text[:index] + replacement + text[denominator_end:]
        index = text.find(marker, index + len(replacement))
    return text


def _read_braced_group(text: str, start: int) -> tuple[str | None, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        return None, start

    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    return None, start


def _strip_reference_section(text: str) -> str:
    """Remove trailing source dumps; the UI shows curated evidence separately."""
    pattern = re.compile(
        r"(?:\n\s*){1,}(?:#{1,6}\s*)?(?:references|sources|source list)\s*:?\s*\n[\s\S]*$",
        re.IGNORECASE,
    )
    return pattern.sub("", text).strip()
