import numpy as np

from evidence_rag.chunker import Chunk
from evidence_rag.index import VectorIndex


def make_index() -> VectorIndex:
    chunks = [Chunk(id=f"d#{i}", source="d.md", heading="H", text=f"t{i}") for i in range(3)]
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    return VectorIndex(chunks, vectors, "fake")


def vec(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_search_ranks_by_similarity():
    hits = make_index().search(vec(0, 1), k=2)
    assert [c.id for c, _ in hits] == ["d#1", "d#2"]
    assert hits[0][1] > hits[1][1]


def test_search_k_larger_than_index():
    assert len(make_index().search(vec(1, 0), k=10)) == 3


def test_save_and_load_roundtrip(tmp_path):
    index = make_index()
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.model_name == "fake"
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert np.allclose(loaded.vectors, index.vectors)


def test_empty_index_returns_nothing():
    empty = VectorIndex([], np.zeros((0, 2), dtype=np.float32), "fake")
    assert empty.search(vec(1, 0)) == []
