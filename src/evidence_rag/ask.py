from __future__ import annotations

import os
import sys
from pathlib import Path

from .embedder import Embedder
from .index import VectorIndex
from .llm import DEFAULT_MODEL, CachedLLM, GroqLLM
from .rag import answer_question, clean_heading


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print('usage: python -m evidence_rag.ask "your question"')
        return 2
    index = VectorIndex.load(Path("data/index"))
    model = os.environ.get("EVIDENCE_RAG_MODEL", DEFAULT_MODEL)
    answer = answer_question(
        " ".join(argv[1:]), index, Embedder(index.model_name), CachedLLM(GroqLLM()), model
    )
    print(answer.text)
    print("\nSources:")
    for chunk in answer.cited:
        print(f"  - {chunk.source} > {clean_heading(chunk.heading)}")
    if answer.invalid_citations:
        print(f"  ! invalid citation numbers: {answer.invalid_citations}")
    u = answer.usage
    print(f"\n[{model} | cached={u.cached} | tokens in/out: {u.prompt_tokens}/{u.completion_tokens}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
