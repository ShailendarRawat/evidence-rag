from __future__ import annotations

import sys

from .eval import SYSTEMS, load_questions
from .rag import clean_heading


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in SYSTEMS:
        print(f"usage: python -m evidence_rag.show <{'|'.join(SYSTEMS)}> <question id> ...")
        return 2
    questions = {q.id: q for q in load_questions()}
    unknown = [qid for qid in argv[2:] if qid not in questions]
    if unknown:
        print(f"unknown question ids: {unknown}")
        return 2
    _, ask = SYSTEMS[argv[1]]()
    for qid in argv[2:]:
        q = questions[qid]
        answer = ask(q.question)
        print(f"\n===== {qid}: {q.question}")
        print(f"expected: {list(q.expected_sources)}  must_include: {list(q.must_include)}\n")
        print(answer.text)
        if answer.trace:
            print("trace:\n  " + "\n  ".join(answer.trace))
        print("\ncited:")
        for chunk in answer.cited:
            print(f"  {chunk.source} > {clean_heading(chunk.heading)}")
        print("retrieved (score):")
        for chunk, score in answer.retrieved:
            print(f"  {score:.3f}  {chunk.source} > {clean_heading(chunk.heading)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
