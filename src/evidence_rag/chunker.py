from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

FENCE = "`" * 3
HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*$")
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading_path, body) pairs. Ignores '#' lines inside code fences."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    heading = ""
    in_fence = False

    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            sections.append((heading, body))
        current.clear()

    for line in markdown.splitlines():
        if line.lstrip().startswith(FENCE):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
            heading = " > ".join(title for _, title in stack)
        else:
            current.append(line)
    flush()
    return sections


def iter_blocks(body: str) -> Iterator[str]:
    """Yield paragraphs; a code fence is never split, even if it has blank lines."""
    block: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if line.lstrip().startswith(FENCE):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if block:
                yield "\n".join(block)
                block = []
        else:
            block.append(line)
    if block:
        yield "\n".join(block)


def pack(body: str, max_chars: int, overlap: int) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for block in iter_blocks(body):
        if cur and len("\n\n".join([*cur, block])) > max_chars:
            out.append("\n\n".join(cur))
            tail = cur[-1]
            cur = [tail] if len(tail) <= overlap else []
        cur.append(block)
    if cur:
        out.append("\n\n".join(cur))
    return out


def chunk_document(
    source: str, markdown: str, max_chars: int = 1500, overlap: int = 200
) -> list[Chunk]:
    markdown = FRONT_MATTER.sub("", markdown, count=1)
    chunks: list[Chunk] = []
    for heading, body in split_sections(markdown):
        for piece in pack(body, max_chars, overlap):
            chunk_id = f"{source}#{len(chunks)}"
            chunks.append(Chunk(id=chunk_id, source=source, heading=heading, text=piece))
    return chunks
