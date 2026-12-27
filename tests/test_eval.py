from evidence_rag.chunker import Chunk
from evidence_rag.eval import Question, score, summarize, validate
from evidence_rag.llm import LLMResult
from evidence_rag.rag import Answer


def chunk(source):
    return Chunk(id=f"{source}#0", source=source, heading="H", text="t")


def make_answer(text, retrieved, cited, refused=False):
    return Answer(
        question="q",
        text=text,
        retrieved=[(chunk(s), 0.9) for s in retrieved],
        cited=[chunk(s) for s in cited],
        invalid_citations=[],
        refused=refused,
        usage=LLMResult(text=text, prompt_tokens=10, completion_tokens=5),
    )


Q = Question(id="q", question="?", kind="answerable", expected_sources=("a.md",),
             must_include=("None",))


def test_fully_correct_answer():
    assert score(Q, make_answer("Use None [1]", ["a.md"], ["a.md"])).correct


def test_right_retrieval_but_wrong_citation_is_incorrect():
    result = score(Q, make_answer("Use None [1]", ["a.md", "b.md"], ["b.md"]))
    assert result.retrieval_hit and not result.citation_ok and not result.correct


def test_missing_keyword_is_incorrect():
    result = score(Q, make_answer("Use a default [1]", ["a.md"], ["a.md"]))
    assert result.citation_ok and not result.keyword_ok and not result.correct


def test_require_all_needs_every_source():
    q = Question(id="m", question="?", kind="answerable",
                 expected_sources=("a.md", "b.md"), require_all=True)
    assert not score(q, make_answer("x [1]", ["a.md"], ["a.md"])).retrieval_hit
    assert score(q, make_answer("x [1][2]", ["a.md", "b.md"], ["a.md", "b.md"])).correct


def test_unanswerable_must_be_refused():
    q = Question(id="u", question="?", kind="unanswerable")
    assert score(q, make_answer("I can't find this", ["a.md"], [], refused=True)).correct
    assert not score(q, make_answer("It is Paris", ["a.md"], [])).correct


def test_wrongly_refused_answerable_is_counted():
    refused = score(Q, make_answer("I can't find this", ["a.md"], [], refused=True))
    assert not refused.correct
    assert summarize([refused])["wrongly_refused_rate"] == 1.0


def test_validate_flags_unknown_source_and_duplicate_ids():
    bad = Question(id="q", question="?", kind="answerable", expected_sources=("zzz.md",))
    problems = validate([Q, bad], {"a.md"})
    assert any("unknown source" in p for p in problems)
    assert any("duplicate id" in p for p in problems)
