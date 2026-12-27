from __future__ import annotations

import time
from pathlib import Path

from .embedder import Embedder
from .index import VectorIndex, load_chunks


def main() -> int:
    chunks = load_chunks(Path("data/chunks.jsonl"))
    embedder = Embedder()
    texts = [f"{c.heading}\n{c.text}" for c in chunks]
    start = time.perf_counter()
    vectors = embedder.encode_documents(texts)
    VectorIndex(chunks, vectors, embedder.model_name).save(Path("data/index"))
    elapsed = time.perf_counter() - start
    print(f"embedded {len(chunks)} chunks, dim {vectors.shape[1]}, in {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
