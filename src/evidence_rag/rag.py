from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .chunker import Chunk
from .index import VectorIndex
from .llm import LLM, LLMResult

REFUSAL = "I can't find this in the documentation."
MAX_PASSAGE_CHARS = 2000
SYSTEM = (
    "You answer questions about the FastAPI framework using ONLY the numbered context "
    "passages provided. Rules: (1) After every claim, cite the supporting passage number "
    "like [1]. (2) Never use knowledge from outside the passages. (3) If the passages do "
    f"not contain the answer, reply exactly: {REFUSAL} (4) Be concise; include code only "
    "if a passage shows it. (5) Write citations with plain ASCII square brackets like [1], "
    "never other bracket styles."
)
CITATION = re.compile(r"(?<!\w)\[(\d+)\]|\u3010(\d+)[^\u3011]*\u3011")
ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}")


class QueryEncoder(Protocol):
    def encode_query(self, query: str) -> np.ndarray: ...


@dataclass
class Answer:
    question: str
    text: str
    retrieved: list[tuple[Chunk, float]]
    cited: list[Chunk]
    invalid_citations: list[int]
    refused: bool
    usage: LLMResult
    trace: list[str] = field(default_factory=list)
    llm_calls: int = 1


def clean_heading(heading: str) -> str:
    return ANCHOR.sub("", heading)


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    passages = [
        f"[{i}] ({chunk.source} > {clean_heading(chunk.heading)})\n"
        f"{chunk.text[:MAX_PASSAGE_CHARS]}"
        for i, (chunk, _) in enumerate(hits, start=1)
    ]
    return "Context passages:\n\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) citation numbers in order of first appearance."""
    valid: list[int] = []
    invalid: list[int] = []
    for number in (int(a or b) for a, b in CITATION.findall(text)):
        target = valid if 1 <= number <= n_passages else invalid
        if number not in target:
            target.append(number)
    return valid, invalid


def make_answer(question: str, hits: list[tuple[Chunk, float]], result: LLMResult) -> Answer:
    valid, invalid = parse_citations(result.text, len(hits))
    refused = "can't find this in the documentation" in result.text.replace("\u2019", "'").lower()
    return Answer(
        question=question,
        text=result.text,
        retrieved=hits,
        cited=[hits[n - 1][0] for n in valid],
        invalid_citations=invalid,
        refused=refused,
        usage=result,
    )


def answer_question(
    question: str,
    index: VectorIndex,
    encoder: QueryEncoder,
    llm: LLM,
    model: str,
    k: int = 4,
) -> Answer:
    hits = index.search(encoder.encode_query(question), k=k)
    result = llm.complete(SYSTEM, build_prompt(question, hits), model)
    return make_answer(question, hits, result)
