from __future__ import annotations

import os
from pathlib import Path

from .eval import load_questions, sources_match
from .index import VectorIndex


def main() -> int:
    from .embedder import Embedder

    index_dir = Path(os.environ.get("EVIDENCE_RAG_INDEX", "data/index"))
    index = VectorIndex.load(index_dir)
    encoder = Embedder(index.model_name)
    questions = [q for q in load_questions() if q.kind == "answerable"]
    hit4 = hit8 = 0
    reciprocal = 0.0
    misses: list[str] = []
    for q in questions:
        hits = index.search(encoder.encode_query(q.question), k=8)
        sources = [chunk.source for chunk, _ in hits]
        ok4 = sources_match(q, set(sources[:4]))
        ok8 = sources_match(q, set(sources))
        hit4 += ok4
        hit8 += ok8
        rank = next((i for i, s in enumerate(sources, 1) if s in q.expected_sources), None)
        reciprocal += 1 / rank if rank else 0.0
        if not ok4:
            tag = "in top 8" if ok8 else "MISSED"
            misses.append(f"  {q.id} [{tag}] expected {list(q.expected_sources)}")
    n = len(questions)
    print(f"{index.model_name}  ({index_dir}, {len(index.chunks)} chunks)")
    print(f"hit@4 {hit4}/{n} ({hit4 / n:.0%})   hit@8 {hit8}/{n} ({hit8 / n:.0%})   "
          f"MRR {reciprocal / n:.3f}")
    print("\n".join(misses))
    threshold = float(os.environ.get("EVIDENCE_RAG_MIN_HIT4", "0"))
    if hit4 / n < threshold:
        print(f"FAIL: hit@4 {hit4 / n:.2f} is below the required {threshold:.2f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
