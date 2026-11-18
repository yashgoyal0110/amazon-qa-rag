"""The four retrieval strategies compared in this project.

Every retriever answers one question: "which k passages of THIS product best match the question?"
Retrieval is per product, because the shopper is already on a product page.
"""
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .data import chunks_by_product
from .text import tokenize


class NoRetriever:
    """S0: the LLM gets no evidence at all (reference point for hallucination)."""
    name = "S0"

    def __init__(self, chunk_words=120):
        self.chunk_words = chunk_words

    def search(self, question, asin, k=5):
        return []


class BM25Retriever:
    """S1: classic keyword search. Great for exact model names like 'S4' or 'iPhone 6'."""
    name = "S1"

    def __init__(self, chunk_words=120):
        self.chunk_words = chunk_words
        self._index = {}

    def _bm25(self, asin):
        if asin not in self._index:
            passages = chunks_by_product(self.chunk_words)[asin]
            self._index[asin] = BM25Okapi([tokenize(t) or ["_"] for t in passages.text])
        return self._index[asin]

    def scores(self, question, asin):
        return self._bm25(asin).get_scores(tokenize(question))

    def search(self, question, asin, k=5):
        return _top_k(chunks_by_product(self.chunk_words)[asin], self.scores(question, asin), k)


@lru_cache(maxsize=2)
def get_embedder(model_name):
    from .embeddings import GeminiEmbedder
    return GeminiEmbedder(model_name)


class SemanticRetriever:
    """S2: embeddings match meaning, e.g. 'battery life' ~ 'how long does it last'.

    Embeddings come from the Gemini embedding API, so nothing heavy runs on the laptop.
    """
    name = "S2"

    def __init__(self, chunk_words=120, model_name="gemini-embedding-001"):
        self.chunk_words = chunk_words
        self.model_name = model_name
        self._vectors = {}

    @property
    def embedder(self):
        return get_embedder(self.model_name)

    def prepare(self, asins, queries=()):
        """Embed the passages of many products (and optionally the questions) in a few batched API calls."""
        todo = [a for a in dict.fromkeys(asins) if a not in self._vectors]
        if todo:
            groups = chunks_by_product(self.chunk_words)
            vectors = self.embedder.embed([t for a in todo for t in groups[a].text])
            start = 0
            for a in todo:
                n = len(groups[a])
                self._vectors[a] = vectors[start:start + n]
                start += n
        if len(queries):
            self.embedder.embed(list(queries), task="RETRIEVAL_QUERY")   # fills the cache

    def scores(self, question, asin):
        self.prepare([asin])
        q = self.embedder.embed([question], task="RETRIEVAL_QUERY")[0]
        return self._vectors[asin] @ q   # cosine similarity

    def search(self, question, asin, k=5):
        return _top_k(chunks_by_product(self.chunk_words)[asin], self.scores(question, asin), k)


class HybridRetriever:
    """S3: combine BM25 and semantic rankings with Reciprocal Rank Fusion (RRF).

    RRF score of a passage = 1/(60 + rank in BM25) + 1/(60 + rank in semantic).
    A passage ranked well by either method rises to the top.
    """
    name = "S3"

    def __init__(self, chunk_words=120, model_name="gemini-embedding-001", rrf_k=60):
        self.chunk_words = chunk_words
        self.bm25 = BM25Retriever(chunk_words)
        self.semantic = SemanticRetriever(chunk_words, model_name)
        self.rrf_k = rrf_k

    def prepare(self, asins, queries=()):
        self.semantic.prepare(asins, queries)

    def scores(self, question, asin):
        fused = np.zeros(len(chunks_by_product(self.chunk_words)[asin]))
        for s in (self.bm25.scores(question, asin), self.semantic.scores(question, asin)):
            ranks = np.empty(len(s), dtype=int)
            ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
            fused += 1.0 / (self.rrf_k + ranks)
        return fused

    def search(self, question, asin, k=5):
        return _top_k(chunks_by_product(self.chunk_words)[asin], self.scores(question, asin), k)


class RandomRetriever:
    """Sanity check only (not a strategy): k random passages. Retrieval must beat this."""
    name = "random"

    def __init__(self, chunk_words=120, seed=42):
        self.chunk_words = chunk_words
        self.rng = np.random.default_rng(seed)

    def search(self, question, asin, k=5):
        passages = chunks_by_product(self.chunk_words)[asin]
        return _top_k(passages, self.rng.random(len(passages)), k)


def _top_k(passages, scores, k):
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    hits = passages.iloc[order].copy()
    hits["score"] = np.asarray(scores)[order]
    return hits.to_dict("records")


def make_retriever(cfg):
    if cfg.strategy == "S0":
        return NoRetriever(cfg.chunk_words)
    if cfg.strategy == "S1":
        return BM25Retriever(cfg.chunk_words)
    if cfg.strategy == "S2":
        return SemanticRetriever(cfg.chunk_words, cfg.embedding_model)
    if cfg.strategy == "S3":
        return HybridRetriever(cfg.chunk_words, cfg.embedding_model)
    raise ValueError(f"Unknown strategy {cfg.strategy!r}")
