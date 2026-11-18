"""One-time deployment step (M5): embed every knowledge-base passage in advance.

Without this, the first question about a product has to wait while its passages are embedded
(~1.7 s median). With it, only the question itself is embedded at request time.

    python scripts/precompute_embeddings.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragqa.config import FINAL_CONFIG  # noqa: E402
from ragqa.data import load_chunks  # noqa: E402
from ragqa.retrievers import get_embedder  # noqa: E402

texts = list(load_chunks(FINAL_CONFIG.chunk_words).text)
embedder = get_embedder(FINAL_CONFIG.embedding_model)
start = time.time()
step = 5000
for i in range(0, len(texts), step):
    embedder.embed(texts[i:i + step])              # cached passages are skipped
    print(f"{min(i + step, len(texts)):,} / {len(texts):,} passages  ({time.time() - start:.0f} s)", flush=True)
print("done")
