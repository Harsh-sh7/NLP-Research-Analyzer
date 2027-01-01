"""Passage chunking and ranking for the research agent.

Three ranking modes:
  tfidf      lexical match, no model needed
  embedding  all-MiniLM-L6-v2 through ONNX Runtime (no PyTorch, so it fits small servers)
  hybrid     reciprocal rank fusion of the two

If the embedding model cannot be loaded, ranking falls back to TF-IDF and logs a warning.
"""
import logging
import os
import threading
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "Xenova/all-MiniLM-L6-v2"  # ONNX build of sentence-transformers' MiniLM, 8-bit weights
# Inside the project, so a model fetched at build time is still there at runtime.
MODEL_CACHE = Path(__file__).resolve().parents[2] / ".model_cache"
MODES = ("tfidf", "embedding", "hybrid")
RRF_K = 60  # standard reciprocal-rank-fusion constant

_model = None
_model_lock = threading.Lock()


def default_mode() -> str:
    mode = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    if mode not in MODES:
        logger.warning("Unknown RETRIEVAL_MODE %r, using 'hybrid'", mode)
        return "hybrid"
    return mode


def _get_model():
    """Load the ONNX model once per process."""
    global _model
    with _model_lock:
        if _model is None:
            from fastembed import TextEmbedding
            from fastembed.common.model_description import ModelSource, PoolingType

            TextEmbedding.add_custom_model(
                model=EMBEDDING_MODEL,
                pooling=PoolingType.MEAN,
                normalization=True,
                sources=ModelSource(hf=EMBEDDING_MODEL),
                dim=384,
                model_file="onnx/model_quantized.onnx",
            )
            _model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(MODEL_CACHE), threads=1)
        return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return one unit-length vector per text. Raises if the model is unavailable."""
    vectors = np.array(list(_get_model().embed(texts, batch_size=1)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def chunk_text(text: str, chunk_words: int = 180, overlap: int = 30) -> list[str]:
    """Split text into overlapping word windows.

    MiniLM reads at most 256 tokens, so longer chunks would be silently cut off.
    """
    words = text.split()
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_words])
        if len(chunk) > 50:
            chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
    return chunks


def _tfidf_scores(texts: list[str], queries: list[str]) -> np.ndarray:
    try:
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        matrix = vectorizer.fit_transform(texts)
    except ValueError:  # no usable vocabulary, e.g. only stop words
        return np.zeros((len(queries), len(texts)))
    return cosine_similarity(vectorizer.transform(queries), matrix)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Turn scores into 0-based ranks per row (0 = best)."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(scores.shape[1])[None, :], axis=1)
    return ranks


def score_passages(texts: list[str], queries: list[str], mode: str | None = None) -> np.ndarray:
    """Score every text against every query. Shape: (len(queries), len(texts))."""
    mode = mode or default_mode()
    if mode == "tfidf":
        return _tfidf_scores(texts, queries)

    try:
        vectors = embed_texts(texts + queries)
    except Exception as exc:  # model download or load failed: degrade, don't crash the job
        logger.warning("Embedding model unavailable (%s); using TF-IDF", exc)
        return _tfidf_scores(texts, queries)

    semantic = vectors[len(texts):] @ vectors[:len(texts)].T
    if mode == "embedding":
        return semantic

    lexical = _tfidf_scores(texts, queries)
    return 1 / (RRF_K + _ranks(semantic)) + 1 / (RRF_K + _ranks(lexical))


def top_passages(texts: list[str], queries: list[str], k: int = 3,
                 mode: str | None = None) -> list[list[int]]:
    """Return the indices of the best k texts for each query, best first."""
    if not texts or not queries:
        return [[] for _ in queries]
    scores = score_passages(texts, queries, mode)
    return [list(map(int, np.argsort(-row, kind="stable")[:k])) for row in scores]
