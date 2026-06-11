from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import RagSettings


@dataclass(frozen=True)
class OcrResponse:
    text: str
    raw: dict


def chat_with_ocr(
    prompt: str,
    settings: RagSettings,
    max_tokens: int = 300,
) -> OcrResponse:
    payload = {
        "model": settings.ocr_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    raw = _post_chat_completions(settings, payload)
    return OcrResponse(text=_extract_text(raw), raw=raw)


def image_ocr(
    image_bytes: bytes,
    settings: RagSettings,
    prompt: str = "Extract all readable text from this PDF page. Preserve line order where possible.",
    max_tokens: int = 2048,
) -> OcrResponse:
    import base64

    encoded = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": settings.ocr_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                ],
            }
        ],
        "max_tokens": max_tokens,
    }
    raw = _post_chat_completions(settings, payload)
    return OcrResponse(text=_extract_text(raw), raw=raw)


def check_ocr(settings: RagSettings) -> OcrResponse:
    return chat_with_ocr(
        "Hello, what can you do?",
        settings=settings,
        max_tokens=100,
    )


def _post_chat_completions(settings: RagSettings, payload: dict) -> dict:
    url = _chat_completions_url(settings.ocr_base_url)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if settings.ocr_api_key:
        headers["Authorization"] = f"Bearer {settings.ocr_api_key}"

    request = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=settings.ocr_timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OCR HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"OCR connection failed: {exc}") from exc


def _chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def _extract_text(raw: dict) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""
