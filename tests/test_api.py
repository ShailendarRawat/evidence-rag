import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from evidence_rag import api  # noqa: E402
from evidence_rag.chunker import Chunk  # noqa: E402
from evidence_rag.llm import LLMResult  # noqa: E402
from evidence_rag.rag import Answer  # noqa: E402

client = TestClient(api.app)  # not used as a context manager: model loading is skipped


def fake_answer():
    chunk = Chunk(id="a.md#0", source="a.md", heading="Title { #title } > Sub { #sub }", text="t")
    return Answer(
        question="q",
        text="Use None [1].",
        retrieved=[(chunk, 0.9)],
        cited=[chunk, chunk],
        invalid_citations=[],
        refused=False,
        usage=LLMResult(text="x", prompt_tokens=10, completion_tokens=5),
        trace=["retrieve 'q': best score 0.90"],
        llm_calls=2,
    )


def test_health_without_models_loaded():
    assert client.get("/health").json() == {"status": "ok", "chunks": 0}


def test_ask_returns_structured_answer_with_deduplicated_sources(monkeypatch):
    monkeypatch.setitem(api.state, "agent", lambda question: fake_answer())
    response = client.post("/ask", json={"question": "How do I do X?"})
    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "agent"
    assert body["answer"] == "Use None [1]."
    assert body["sources"] == [{"source": "a.md", "heading": "Title > Sub"}]
    assert body["llm_calls"] == 2 and body["prompt_tokens"] == 10
    assert body["refused"] is False


def test_too_short_question_is_rejected():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_unknown_mode_is_rejected():
    response = client.post("/ask", json={"question": "How do I do X?", "mode": "bogus"})
    assert response.status_code == 422


def test_models_not_loaded_gives_503():
    assert client.post("/ask", json={"question": "How do I do X?"}).status_code == 503


def test_provider_error_becomes_502_without_details(monkeypatch):
    def boom(question):
        raise RuntimeError("Groq API error 429: secret details")

    monkeypatch.setitem(api.state, "agent", boom)
    response = client.post("/ask", json={"question": "How do I do X?"})
    assert response.status_code == 502
    assert response.json() == {"detail": "LLM provider error"}


def test_display_text_normalises_citations_and_odd_unicode():
    raw = "Use\u202f`None`\u30101\u2020L1-L9\u3011, non\u2011optional"
    assert api.display_text(raw) == "Use `None`[1], non-optional"
