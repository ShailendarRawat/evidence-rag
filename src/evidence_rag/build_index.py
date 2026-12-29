from __future__ import annotations

import sys
import time
from pathlib import Path

from .embedder import MODEL_NAME, Embedder
from .index import VectorIndex, load_chunks


def index_dir(model_name: str) -> Path:
    if model_name == MODEL_NAME:
        return Path("data/index")
    return Path(f"data/index-{model_name.split('/')[-1]}")


def main(argv: list[str]) -> int:
    model_name = argv[1] if len(argv) > 1 else MODEL_NAME
    chunks = load_chunks(Path("data/chunks.jsonl"))
    embedder = Embedder(model_name)
    texts = [f"{c.heading}\n{c.text}" for c in chunks]
    start = time.perf_counter()
    vectors = embedder.encode_documents(texts)
    target = index_dir(model_name)
    VectorIndex(chunks, vectors, embedder.model_name).save(target)
    elapsed = time.perf_counter() - start
    print(f"{model_name}: embedded {len(chunks)} chunks, dim {vectors.shape[1]}, "
          f"in {elapsed:.0f}s -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
