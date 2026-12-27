from evidence_rag.chunker import FENCE, chunk_document, split_sections


def test_splits_on_headings_and_tracks_path():
    md = "# Title\nintro\n\n## A\nalpha\n\n## B\nbeta\n"
    assert split_sections(md) == [
        ("Title", "intro"),
        ("Title > A", "alpha"),
        ("Title > B", "beta"),
    ]


def test_hash_inside_code_fence_is_not_a_heading():
    md = f"# T\n{FENCE}bash\n# comment\nls\n{FENCE}\n"
    sections = split_sections(md)
    assert len(sections) == 1
    assert "# comment" in sections[0][1]


def test_chunks_respect_max_chars():
    body = "\n\n".join("word " * 40 for _ in range(30))
    chunks = chunk_document("a.md", "# T\n" + body, max_chars=1000, overlap=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)


def test_ids_are_unique_and_stable():
    md = "# T\nintro\n\n## A\nalpha\n\n## B\nbeta\n"
    ids = [c.id for c in chunk_document("a.md", md)]
    assert ids == ["a.md#0", "a.md#1", "a.md#2"]


def test_front_matter_is_removed():
    md = "---\ntitle: x\n---\n# T\nbody\n"
    chunks = chunk_document("a.md", md)
    assert all("title: x" not in c.text for c in chunks)
