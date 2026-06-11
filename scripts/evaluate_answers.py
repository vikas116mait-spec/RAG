from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


INSUFFICIENT_MESSAGE = "I could not find enough supporting evidence in the indexed PDF to answer that correctly."


@dataclass(frozen=True)
class AnswerCase:
    name: str
    question: str
    top_k: int
    expected_answer_terms: tuple[str, ...] = ()
    expected_source_terms: tuple[str, ...] = ()
    min_sources: int = 1
    expect_insufficient: bool = False


@dataclass
class CaseResult:
    name: str
    question: str
    passed: bool
    failures: list[str]
    answer: str
    source_count: int
    sources: list[dict]


CASES: tuple[AnswerCase, ...] = (
    AnswerCase(
        name="summary_abstract",
        question="Summarize the indexed PDF in three bullet points.",
        top_k=4,
        expected_answer_terms=("large language model", "fine-tuning", "pipeline"),
        expected_source_terms=("Abstract", "Low-Rank Adaptation"),
        min_sources=2,
    ),
    AnswerCase(
        name="ppo_benefits",
        question="What are the benefits of PPO?",
        top_k=4,
        expected_answer_terms=("stability", "implementation", "PPO"),
        expected_source_terms=("Benefits of PPO", "Stability"),
        min_sources=1,
    ),
    AnswerCase(
        name="lora_reduces",
        question="What does LoRA reduce in fine-tuning?",
        top_k=4,
        expected_answer_terms=("computational", "memory", "trainable parameters"),
        expected_source_terms=("LoRA aims to reduce", "trainable parameters"),
        min_sources=1,
    ),
    AnswerCase(
        name="authors",
        question="Who are the authors of the report?",
        top_k=4,
        expected_answer_terms=("Venkatesh", "Ahtsham", "Aafaq", "Arsalan"),
        expected_source_terms=("Venkatesh", "Arsalan Shahid"),
        min_sources=1,
    ),
    AnswerCase(
        name="unsupported_refund",
        question="What is the refund deadline?",
        top_k=4,
        expect_insufficient=True,
        min_sources=0,
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fixed RAG answer-quality cases against the API.")
    parser.add_argument("--base-url", default="http://localhost:8008", help="RAG API base URL.")
    parser.add_argument("--json-out", default="reports/rag_answer_quality_latest.json", help="JSON report path.")
    parser.add_argument("--md-out", default="reports/rag_answer_quality_latest.md", help="Markdown report path.")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout per case.")
    args = parser.parse_args()

    results = [run_case(args.base_url.rstrip("/"), case, timeout=args.timeout) for case in CASES]
    passed = sum(1 for result in results if result.passed)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "passed": passed,
        "total": len(results),
        "results": [asdict(result) for result in results],
    }

    json_path = Path(args.json_out)
    md_path = Path(args.md_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"Answer quality: {passed}/{len(results)} passed")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status} {result.name}: {result.question}")
        if result.failures:
            for failure in result.failures:
                print(f"  - {failure}")
    return 0 if passed == len(results) else 1


def run_case(base_url: str, case: AnswerCase, timeout: float) -> CaseResult:
    try:
        payload = ask(base_url, case.question, case.top_k, timeout=timeout)
    except Exception as exc:
        return CaseResult(
            name=case.name,
            question=case.question,
            passed=False,
            failures=[f"request failed: {exc}"],
            answer="",
            source_count=0,
            sources=[],
        )

    answer = str(payload.get("answer") or "")
    sources = payload.get("results") or []
    failures = validate_case(case, answer, sources)
    return CaseResult(
        name=case.name,
        question=case.question,
        passed=not failures,
        failures=failures,
        answer=answer,
        source_count=len(sources),
        sources=[
            {
                "source_name": source.get("source_name"),
                "page_number": source.get("page_number"),
                "page_index": source.get("page_index"),
                "chunk_index": source.get("chunk_index"),
                "score": source.get("score"),
                "text_preview": str(source.get("text") or "")[:320],
            }
            for source in sources
        ],
    )


def validate_case(case: AnswerCase, answer: str, sources: list[dict]) -> list[str]:
    failures: list[str] = []
    answer_lower = answer.lower()
    source_text = "\n".join(str(source.get("text") or "") for source in sources)
    source_lower = source_text.lower()

    if case.expect_insufficient:
        if INSUFFICIENT_MESSAGE.lower() not in answer_lower:
            failures.append("expected insufficient-evidence answer")
        if sources:
            failures.append(f"expected no sources, got {len(sources)}")
        return failures

    if INSUFFICIENT_MESSAGE.lower() in answer_lower:
        failures.append("got insufficient-evidence answer for supported case")
    if len(sources) < case.min_sources:
        failures.append(f"expected at least {case.min_sources} sources, got {len(sources)}")
    for term in case.expected_answer_terms:
        if term.lower() not in answer_lower:
            failures.append(f"answer missing term: {term}")
    for term in case.expected_source_terms:
        if term.lower() not in source_lower:
            failures.append(f"sources missing term: {term}")
    failures.extend(validate_citations(answer, len(sources)))
    return failures


def validate_citations(answer: str, source_count: int) -> list[str]:
    failures: list[str] = []
    for match in re.finditer(r"\[([0-9,\s]+)\]", answer):
        for raw_number in match.group(1).split(","):
            number = int(raw_number.strip())
            if number < 1 or number > source_count:
                failures.append(f"citation [{number}] is outside returned source range 1..{source_count}")
    return failures


def ask(base_url: str, question: str, top_k: int, timeout: float) -> dict:
    body = json.dumps({"question": question, "top_k": top_k, "generate": True}).encode("utf-8")
    request = Request(
        f"{base_url}/ask",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"connection failed: {exc}") from exc


def render_markdown(report: dict) -> str:
    lines = [
        "# RAG Answer Quality Report",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Base URL: `{report['base_url']}`",
        f"- Passed: `{report['passed']}/{report['total']}`",
        "",
    ]
    for result in report["results"]:
        status = "PASS" if result["passed"] else "FAIL"
        lines.extend(
            [
                f"## {status} - {result['name']}",
                "",
                f"**Question:** {result['question']}",
                "",
                "**Answer:**",
                "",
                result["answer"] or "<empty>",
                "",
                f"**Sources:** {result['source_count']}",
                "",
            ]
        )
        if result["failures"]:
            lines.append("**Failures:**")
            lines.extend(f"- {failure}" for failure in result["failures"])
            lines.append("")
        for index, source in enumerate(result["sources"], start=1):
            page = source["page_number"] if source["page_number"] is not None else "?"
            lines.append(
                f"- [{index}] page {page}, chunk {source['chunk_index']}, score {source['score']}: "
                f"{source['text_preview']}"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
