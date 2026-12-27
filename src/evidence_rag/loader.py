from __future__ import annotations

from pathlib import Path


def load_markdown(root: Path) -> list[tuple[str, str]]:
    """Return (relative_path, text) for every .md file under root, sorted."""
    return [
        (str(path.relative_to(root)), path.read_text(encoding="utf-8"))
        for path in sorted(root.rglob("*.md"))
    ]
