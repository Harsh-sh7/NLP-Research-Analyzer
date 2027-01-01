import numpy as np
import pytest

from backend import modeling
from backend.agent.tools import retrieval

TEXTS = ["Cats sleep most of the day.", "Interest rates rose in March.", "The stadium was full."]


def fake_embed(texts):
    """Two-dimensional vectors: animal text points one way, everything else the other."""
    return np.array([[1.0, 0.0] if ("Cats" in t or "kitten" in t) else [0.0, 1.0] for t in texts])


def test_chunks_overlap_and_cover_the_whole_text():
    words = [f"w{i}" for i in range(400)]
    chunks = retrieval.chunk_text(" ".join(words), chunk_words=180, overlap=30)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]
    assert {w for c in chunks for w in c.split()} == set(words)


def test_tfidf_finds_matching_words():
    assert retrieval.top_passages(TEXTS, ["interest rates"], k=1, mode="tfidf") == [[1]]


def test_embeddings_find_meaning_without_shared_words(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    assert retrieval.top_passages(TEXTS, ["a kitten napping"], k=1, mode="embedding") == [[0]]


def test_hybrid_ranks_first_what_both_methods_prefer(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    assert retrieval.top_passages(TEXTS, ["Cats sleep"], k=1, mode="hybrid") == [[0]]


@pytest.mark.parametrize("mode", ["embedding", "hybrid"])
def test_falls_back_to_tfidf_when_the_model_is_missing(monkeypatch, mode):
    def broken(_texts):
        raise RuntimeError("no model")
    monkeypatch.setattr(retrieval, "embed_texts", broken)
    assert retrieval.top_passages(TEXTS, ["interest rates"], k=1, mode=mode) == [[1]]


def test_empty_input_and_stop_word_only_text():
    assert retrieval.top_passages([], ["q"]) == [[]]
    assert len(retrieval.top_passages(["the and of"], ["the"], k=1, mode="tfidf")[0]) == 1


def test_unknown_mode_falls_back_to_hybrid(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "nonsense")
    assert retrieval.default_mode() == "hybrid"


def test_tfidf_mode_keeps_the_model_off_for_document_analysis(monkeypatch):
    def must_not_load(_texts):
        raise AssertionError("embedding model was used")
    monkeypatch.setattr(modeling, "embed_texts", must_not_load)
    monkeypatch.setattr(modeling.logger, "warning", lambda *_a: pytest.fail("tried to load the model"))
    monkeypatch.setenv("RETRIEVAL_MODE", "tfidf")
    assert modeling.compute_semantic_embeddings(TEXTS)[1] == "lsa"
