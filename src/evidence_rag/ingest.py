from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .chunker import chunk_document
from .loader import load_markdown


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m evidence_rag.ingest <fastapi_repo_dir>")
        return 2
    root = Path(argv[1])
    docs = load_markdown(root / "docs" / "en" / "docs", root / "docs_src")
    chunks = [c for source, text in docs for c in chunk_document(source, text)]
    out = Path("data/chunks.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    avg = sum(len(c.text) for c in chunks) / max(len(chunks), 1)
    print(f"{len(docs)} documents -> {len(chunks)} chunks (avg {avg:.0f} chars) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
