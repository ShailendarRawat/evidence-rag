import numpy as np
import pytest

from evidence_rag.agent import build_agent, merge_pool, parse_grade
from evidence_rag.chunker import Chunk
from evidence_rag.index import VectorIndex
from evidence_rag.llm import LLMResult


def chunk(i):
    return Chunk(id=f"d#{i}", source="d.md", heading="H", text=f"t{i}")


class Encoder:
    def __init__(self, vector):
        self.vector = np.array(vector, dtype=np.float32)

    def encode_query(self, query):
        return self.vector


class ScriptedLLM:
    def __init__(self, grades):
        self.grades = list(grades)
        self.calls = []

    def complete(self, system, user, model):
        if "judge whether" in system:
            kind, text = "grade", self.grades.pop(0)
        elif "search queries" in system:
            kind, text = "rewrite", "path parameters"
        else:
            kind, text = "generate", "Use it [1]."
        self.calls.append((kind, model))
        return LLMResult(text=text, prompt_tokens=10, completion_tokens=2)


def make_index(vectors):
    chunks = [chunk(i) for i in range(len(vectors))]
    return VectorIndex(chunks, np.array(vectors, dtype=np.float32), "fake")


def test_parse_grade():
    assert parse_grade("SUFFICIENT") == (True, "")
    assert parse_grade("INSUFFICIENT: path params") == (False, "path params")
    assert parse_grade("something unexpected") == (True, "")


def test_merge_pool_dedupes_keeps_best_score_and_truncates():
    merged = merge_pool([(chunk(0), 0.5), (chunk(1), 0.9)], [(chunk(0), 0.8), (chunk(2), 0.1)], 2)
    assert [(c.id, s) for c, s in merged] == [("d#1", 0.9), ("d#0", 0.8)]


def test_rewrite_loop_then_generate():
    pytest.importorskip("langgraph")
    llm = ScriptedLLM(["INSUFFICIENT: path params", "SUFFICIENT"])
    ask = build_agent(make_index([[1, 0], [0, 1]]), Encoder([1, 0]), llm, "big", "small")
    answer = ask("q?")
    assert [kind for kind, _ in llm.calls] == ["grade", "rewrite", "grade", "generate"]
    assert llm.calls[0][1] == "small" and llm.calls[-1][1] == "big"
    assert answer.llm_calls == 4
    assert answer.usage.prompt_tokens == 40
    assert answer.cited and not answer.refused
    assert any("rewrite" in line for line in answer.trace)


def test_stops_rewriting_after_max_rewrites():
    pytest.importorskip("langgraph")
    llm = ScriptedLLM(["INSUFFICIENT: x"] * 3)
    ask = build_agent(make_index([[1, 0]]), Encoder([1, 0]), llm, "big", "small")
    ask("q?")
    kinds = [kind for kind, _ in llm.calls]
    assert kinds == ["grade", "rewrite", "grade", "rewrite", "grade", "generate"]


def test_out_of_domain_question_is_refused_without_any_llm_call():
    pytest.importorskip("langgraph")
    llm = ScriptedLLM([])
    ask = build_agent(make_index([[1, 0]]), Encoder([0, 1]), llm, "big", "small")
    answer = ask("capital of France?")
    assert answer.refused and answer.llm_calls == 0
    assert llm.calls == []
