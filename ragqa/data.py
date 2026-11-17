"""Load the M2 outputs: question splits and the knowledge base (split into chunks)."""
from functools import lru_cache

import pandas as pd

from .config import DATA, SEED


def load_split(name):
    """name: 'train', 'val' or 'test'."""
    return pd.read_csv(DATA / f"{name}.csv")


def sample_questions(split, n, seed=SEED, **filters):
    """A fixed random sample, so every strategy is tested on exactly the same questions."""
    df = load_split(split)
    for column, test in filters.items():
        df = df[test(df[column])]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_kb():
    return pd.read_parquet(DATA / "knowledge_base.parquet")


def chunk_text(text, chunk_words):
    """Split a long text into overlapping windows of ~chunk_words words (20% overlap)."""
    words = text.split()
    if chunk_words <= 0 or len(words) <= chunk_words:
        return [text]
    step = int(chunk_words * 0.8)
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words) - chunk_words + step, step)]


@lru_cache(maxsize=4)
def load_chunks(chunk_words):
    """Knowledge base as passages: one row per chunk, ready for retrieval."""
    rows = []
    for doc in load_kb().itertuples(index=False):
        for i, piece in enumerate(chunk_text(doc.text, chunk_words)):
            rows.append((f"{doc.doc_id}#{i}", doc.doc_id, doc.asin, doc.source, doc.rating, piece))
    return pd.DataFrame(rows, columns=["chunk_id", "doc_id", "asin", "source", "rating", "text"])


@lru_cache(maxsize=4)
def chunks_by_product(chunk_words):
    """{asin: DataFrame of that product's passages}. Retrieval is per product: the shopper is on one product page."""
    return {asin: group.reset_index(drop=True) for asin, group in load_chunks(chunk_words).groupby("asin")}


@lru_cache(maxsize=1)
def product_titles():
    kb = load_kb()
    info = kb[kb.source == "product_info"]
    return dict(zip(info.asin, info.text.str.split("\n").str[0].str.removeprefix("Product: ")))
