import numpy as np

from evidence_rag.chunker import Chunk
from evidence_rag.index import VectorIndex
from evidence_rag.llm import CachedLLM, LLMResult
from evidence_rag.rag import REFUSAL, answer_question, build_prompt, parse_citations


class FakeEncoder:
    def encode_query(self, query):
        return np.array([1, 0], dtype=np.float32)


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def complete(self, system, user, model):
        self.calls += 1
        return LLMResult(text=self.text, prompt_tokens=10, completion_tokens=5)


def make_index():
    chunks = [Chunk(id=f"d#{i}", source="d.md", heading="H", text=f"t{i}") for i in range(3)]
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    return VectorIndex(chunks, vectors, "fake")


def ask(text, k=2):
    return answer_question("q?", make_index(), FakeEncoder(), FakeLLM(text), "m", k=k)


def test_valid_citations_map_to_retrieved_chunks():
    answer = ask("Use None as default [1]. See also [2].")
    assert [c.id for c in answer.cited] == ["d#0", "d#2"]
    assert answer.invalid_citations == []
    assert not answer.refused


def test_invented_citation_numbers_are_flagged():
    answer = ask("Claim [1] and another [7].")
    assert answer.invalid_citations == [7]
    assert [c.id for c in answer.cited] == ["d#0"]


def test_refusal_is_detected():
    answer = ask(REFUSAL)
    assert answer.refused
    assert answer.cited == []


def test_list_indexing_in_code_is_not_a_citation():
    assert parse_citations("Use items[1] here [1]", 4) == ([1], [])


def test_prompt_numbers_passages_and_includes_question():
    hits = make_index().search(np.array([1, 0], dtype=np.float32), k=2)
    prompt = build_prompt("How?", hits)
    assert "[1] (d.md > H)" in prompt
    assert "[2]" in prompt
    assert prompt.endswith("Question: How?")


def test_cache_avoids_second_call(tmp_path):
    inner = FakeLLM("x")
    llm = CachedLLM(inner, tmp_path)
    first = llm.complete("s", "u", "m")
    second = llm.complete("s", "u", "m")
    assert inner.calls == 1
    assert not first.cached
    assert second.cached
    assert second.text == "x"


def test_fullwidth_bracket_citations_are_parsed():
    assert parse_citations("ok\u30102\u3011 and [1]", 4) == ([2, 1], [])


def test_citations_with_line_ranges_are_parsed():
    text = "a\u30101\u2020L1-L9\u3011 and b\u30102\u2020L4-L9\u3011"
    assert parse_citations(text, 4) == ([1, 2], [])
