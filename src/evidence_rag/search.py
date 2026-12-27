from __future__ import annotations

import sys
from pathlib import Path

from .embedder import Embedder
from .index import VectorIndex


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print('usage: python -m evidence_rag.search "your question"')
        return 2
    index = VectorIndex.load(Path("data/index"))
    embedder = Embedder(index.model_name)
    for chunk, score in index.search(embedder.encode_query(" ".join(argv[1:])), k=4):
        print(f"{score:.3f}  {chunk.source}  [{chunk.heading}]")
        print("      " + chunk.text[:200].replace("\n", " ") + "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
