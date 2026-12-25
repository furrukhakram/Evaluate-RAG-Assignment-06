
"""
retrievers.py: two retrievers to compare.

V0: vector search only.
V1: hybrid BM25 keywords plus vectors, merged with RRF.
Both have the same shape: retrieve(question, k) returns the top k chunks.
"""

import numpy as np
from rank_bm25 import BM25Okapi

from chunks import load_chunks

CHUNKS = load_chunks()

_model = None  # Loaded on first use, so importing this file is fast


def embed(texts):
    """Turn a list of texts into vectors, normalised to length 1."""
    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model.encode(texts, normalize_embeddings=True)


_chunk_vectors = None


def chunk_vectors():
    """Embed every chunk once and keep the result."""
    global _chunk_vectors

    if _chunk_vectors is None:
        _chunk_vectors = embed([c["text"] for c in CHUNKS])

    return _chunk_vectors


def vector_ranking(question):
    """Chunk positions sorted from most to least similar to the question."""
    q = embed([question])[0]
    scores = chunk_vectors() @ q
    return list(np.argsort(-scores))


def keyword_ranking(question):
    """Chunk positions sorted by BM25 keyword score."""
    tokenised = [c["text"].lower().split() for c in CHUNKS]
    bm25 = BM25Okapi(tokenised)
    scores = bm25.get_scores(question.lower().split())
    return list(np.argsort(-scores))


def retrieve_v0(question, k=5):
    """Baseline: vectors only."""
    return [CHUNKS[i] for i in vector_ranking(question)[:k]]


def retrieve_v1(question, k=5, rrf_k=60):
    """Hybrid: merge keyword and vector rankings with Reciprocal Rank Fusion."""
    fused = {}

    for ranking in (vector_ranking(question), keyword_ranking(question)):
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0) + 1 / (rrf_k + rank)

    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [CHUNKS[i] for i in best]


RETRIEVERS = {
    "v0": retrieve_v0,
    "v1": retrieve_v1,
}
