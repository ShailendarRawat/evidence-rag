from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .rag import Answer

QUESTIONS_PATH = Path("eval/questions.jsonl")
CHUNKS_PATH = Path("data/chunks.jsonl")
RESULTS_DIR = Path("eval/results")


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    kind: str  # "answerable" or "unanswerable"
    expected_sources: tuple[str, ...] = ()
    require_all: bool = False
    must_include: tuple[str, ...] = ()


@dataclass
class Result:
    id: str
    kind: str
    question: str
    answer: str
    refused: bool
    retrieval_hit: bool | None
    citation_ok: bool | None
    keyword_ok: bool | None
    correct: bool
    invalid_citations: int
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    llm_calls: int
    seconds: float
    retrieved_sources: list[str]
    cited_sources: list[str]
    trace: list[str]


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    questions: list[Question] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            questions.append(
                Question(
                    id=raw["id"],
                    question=raw["question"],
                    kind=raw["kind"],
                    expected_sources=tuple(raw.get("expected_sources", [])),
                    require_all=raw.get("require_all", False),
                    must_include=tuple(raw.get("must_include", [])),
                )
            )
    return questions


def known_sources(path: Path = CHUNKS_PATH) -> set[str]:
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["source"] for line in f if line.strip()}


def source_texts(path: Path = CHUNKS_PATH) -> dict[str, str]:
    texts: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk = json.loads(line)
                texts[chunk["source"]] = texts.get(chunk["source"], "") + "\n" + chunk["text"]
    return texts


def validate(
    questions: list[Question], sources: set[str], texts: dict[str, str] | None = None
) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            problems.append(f"{q.id}: duplicate id")
        seen.add(q.id)
        if q.kind not in ("answerable", "unanswerable"):
            problems.append(f"{q.id}: kind must be answerable or unanswerable")
        if q.kind == "answerable" and not q.expected_sources:
            problems.append(f"{q.id}: answerable question needs expected_sources")
        problems.extend(
            f"{q.id}: unknown source file {s}" for s in q.expected_sources if s not in sources
        )
    for q in questions if texts else []:
        for keyword in q.must_include:
            if not any(keyword.lower() in texts.get(s, "").lower() for s in q.expected_sources):
                problems.append(f"{q.id}: '{keyword}' not found in any expected source")
    return problems


def sources_match(q: Question, found: set[str]) -> bool:
    wanted = set(q.expected_sources)
    return wanted <= found if q.require_all else bool(wanted & found)


def score(q: Question, answer: Answer, seconds: float = 0.0) -> Result:
    retrieval_hit = citation_ok = keyword_ok = None
    if q.kind == "answerable":
        retrieval_hit = sources_match(q, {c.source for c, _ in answer.retrieved})
        citation_ok = not answer.refused and sources_match(q, {c.source for c in answer.cited})
        text = answer.text.lower()
        keyword_ok = all(k.lower() in text for k in q.must_include)
        correct = not answer.refused and citation_ok and keyword_ok
    else:
        correct = answer.refused
    return Result(
        id=q.id,
        kind=q.kind,
        question=q.question,
        answer=answer.text,
        refused=answer.refused,
        retrieval_hit=retrieval_hit,
        citation_ok=citation_ok,
        keyword_ok=keyword_ok,
        correct=correct,
        invalid_citations=len(answer.invalid_citations),
        prompt_tokens=answer.usage.prompt_tokens,
        completion_tokens=answer.usage.completion_tokens,
        cached=answer.usage.cached,
        llm_calls=answer.llm_calls,
        retrieved_sources=[c.source for c, _ in answer.retrieved],
        cited_sources=[c.source for c in answer.cited],
        trace=answer.trace,
        seconds=round(seconds, 2),
    )


def _rate(items: list[Result], predicate: Callable[[Result], bool]) -> float | None:
    return round(sum(1 for r in items if predicate(r)) / len(items), 3) if items else None


def summarize(results: list[Result]) -> dict:
    answerable = [r for r in results if r.kind == "answerable"]
    unanswerable = [r for r in results if r.kind == "unanswerable"]
    fresh = [r.seconds for r in results if not r.cached]
    return {
        "questions": len(results),
        "correct_rate": _rate(results, lambda r: r.correct),
        "retrieval_hit_rate": _rate(answerable, lambda r: bool(r.retrieval_hit)),
        "citation_ok_rate": _rate(answerable, lambda r: bool(r.citation_ok)),
        "wrongly_refused_rate": _rate(answerable, lambda r: r.refused),
        "correct_refusal_rate": _rate(unanswerable, lambda r: r.refused),
        "invalid_citations": sum(r.invalid_citations for r in results),
        "prompt_tokens": sum(r.prompt_tokens for r in results),
        "completion_tokens": sum(r.completion_tokens for r in results),
        "cached_calls": sum(1 for r in results if r.cached),
        "llm_calls": sum(r.llm_calls for r in results),
        "avg_seconds_uncached": round(sum(fresh) / len(fresh), 2) if fresh else None,
    }


def run_eval(questions: list[Question], ask: Callable[[str], Answer]) -> list[Result]:
    results: list[Result] = []
    for q in questions:
        start = time.perf_counter()
        answer = ask(q.question)
        results.append(score(q, answer, time.perf_counter() - start))
    return results


def save_report(name: str, model: str, summary: dict, results: list[Result]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    payload = {
        "system": name,
        "model": model,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_naive() -> tuple[str, Callable[[str], Answer]]:
    from .embedder import Embedder
    from .index import VectorIndex
    from .llm import DEFAULT_MODEL, CachedLLM, GroqLLM
    from .rag import answer_question

    index = VectorIndex.load(Path("data/index"))
    encoder = Embedder(index.model_name)
    llm = CachedLLM(GroqLLM())
    model = os.environ.get("EVIDENCE_RAG_MODEL", DEFAULT_MODEL)
    return model, lambda question: answer_question(question, index, encoder, llm, model)


def build_agent_system() -> tuple[str, Callable[[str], Answer]]:
    from .agent import build_agent
    from .embedder import Embedder
    from .index import VectorIndex
    from .llm import DEFAULT_MODEL, CachedLLM, GroqLLM

    index = VectorIndex.load(Path("data/index"))
    encoder = Embedder(index.model_name)
    llm = CachedLLM(GroqLLM())
    answer_model = os.environ.get("EVIDENCE_RAG_MODEL", DEFAULT_MODEL)
    grader_model = os.environ.get("EVIDENCE_RAG_GRADER_MODEL", "openai/gpt-oss-20b")
    ask = build_agent(index, encoder, llm, answer_model, grader_model)
    return f"{answer_model} + {grader_model} (grader)", ask


SYSTEMS = {"naive": build_naive, "agent": build_agent_system}


def main(argv: list[str]) -> int:
    questions = load_questions()
    texts = source_texts()
    problems = validate(questions, set(texts), texts)
    if problems:
        print("\n".join(problems))
        return 1
    if argv[1:] == ["--check"]:
        print(f"{len(questions)} questions OK")
        return 0
    if len(argv) != 2 or argv[1] not in SYSTEMS:
        print(f"usage: python -m evidence_rag.eval --check | {' | '.join(SYSTEMS)}")
        return 2
    model, ask = SYSTEMS[argv[1]]()
    results = run_eval(questions, ask)
    for r in results:
        status = "PASS" if r.correct else "FAIL"
        print(
            f"{r.id}  {status}  {r.kind:<12} hit={r.retrieval_hit} "
            f"cite={r.citation_ok} kw={r.keyword_ok} refused={r.refused}"
        )
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    print(f"saved {save_report(argv[1], model, summary, results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
