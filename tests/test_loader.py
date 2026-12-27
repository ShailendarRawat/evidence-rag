from evidence_rag.chunker import FENCE
from evidence_rag.loader import load_markdown


def make_corpus(tmp_path, md):
    docs = tmp_path / "docs"
    code = tmp_path / "docs_src" / "app"
    docs.mkdir()
    code.mkdir(parents=True)
    (docs / "a.md").write_text(md, encoding="utf-8")
    (code / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    return docs, tmp_path / "docs_src"


def test_inlines_referenced_code(tmp_path):
    docs, code = make_corpus(tmp_path, "# T\n\n{* ../../docs_src/app/main.py hl[1] *}\n")
    [(source, text)] = load_markdown(docs, code)
    assert source == "a.md"
    assert "print('hi')" in text
    assert FENCE + "python" in text


def test_missing_or_escaping_includes_are_left_alone(tmp_path):
    md = "{* ../../docs_src/nope.py *}\n\n{* ../../docs_src/../secret.txt *}\n"
    docs, code = make_corpus(tmp_path, md)
    [(_, text)] = load_markdown(docs, code)
    assert "TOPSECRET" not in text
    assert "nope.py" in text


def test_excludes_release_notes(tmp_path):
    docs, code = make_corpus(tmp_path, "# T\nx\n")
    (docs / "release-notes.md").write_text("# R\nv1\n", encoding="utf-8")
    assert [source for source, _ in load_markdown(docs, code)] == ["a.md"]


def test_excludes_underscore_files(tmp_path):
    docs, code = make_corpus(tmp_path, "# T\nx\n")
    (docs / "_llm-test.md").write_text("# L\ntest\n", encoding="utf-8")
    assert [source for source, _ in load_markdown(docs, code)] == ["a.md"]
