from __future__ import annotations

import re
from pathlib import Path

from .chunker import FENCE

EXCLUDE = frozenset({"release-notes.md"})
INCLUDE = re.compile(r"^\{\*\s+(\S+)(?:\s+[^*]*?)?\s*\*\}\s*$")


def inline_code(text: str, code_root: Path) -> str:
    """Replace `{* ../../docs_src/x.py hl[1] *}` lines with the file's real code."""
    out: list[str] = []
    for line in text.splitlines():
        match = INCLUDE.match(line.strip())
        if match and "docs_src/" in match.group(1):
            rel = match.group(1).split("docs_src/", 1)[1]
            path = (code_root / rel).resolve()
            if path.is_file() and path.is_relative_to(code_root.resolve()):
                code = path.read_text(encoding="utf-8").rstrip()
                out.append(f"{FENCE}python\n# {rel}\n{code}\n{FENCE}")
                continue
        out.append(line)
    return "\n".join(out)


def load_markdown(
    docs_root: Path,
    code_root: Path | None = None,
    exclude: frozenset[str] = EXCLUDE,
) -> list[tuple[str, str]]:
    """Return (relative_path, text) for every .md file under docs_root, sorted."""
    docs: list[tuple[str, str]] = []
    for path in sorted(docs_root.rglob("*.md")):
        rel = path.relative_to(docs_root).as_posix()
        if rel in exclude or path.name.startswith("_"):
            continue
        text = path.read_text(encoding="utf-8")
        if code_root is not None:
            text = inline_code(text, code_root)
        docs.append((rel, text))
    return docs
