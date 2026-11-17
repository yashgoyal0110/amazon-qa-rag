"""Text embeddings from the Gemini API (runs on Google's servers, not on the laptop), cached on disk."""
import hashlib
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from .config import CACHE, gemini_api_key

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
BATCH = 100          # API limit per request
DIMENSIONS = 768
MAX_WORDS = 1200     # stay below the model's input limit


class GeminiEmbedder:
    def __init__(self, model="gemini-embedding-001", cache_path=CACHE / "embeddings.sqlite", workers=4):
        self.model = model
        self.workers = workers
        self.session = requests.Session()
        self._key = gemini_api_key()
        self._lock = threading.Lock()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def embed(self, texts, task="RETRIEVAL_DOCUMENT"):
        """Return a (len(texts), 768) array of unit-length vectors. Cached texts cost nothing."""
        keys = [hashlib.sha256(f"{self.model}|{task}|{t}".encode()).hexdigest() for t in texts]
        found = self._get(keys)
        missing = [i for i, k in enumerate(keys) if k not in found]
        batches = [missing[i:i + BATCH] for i in range(0, len(missing), BATCH)]
        with ThreadPoolExecutor(self.workers) as ex:
            for idx, vectors in zip(batches, ex.map(lambda b: self._call([texts[i] for i in b], task), batches)):
                new = {keys[i]: v for i, v in zip(idx, vectors)}
                self._put(new)
                found.update(new)
        return np.stack([found[k] for k in keys]) if keys else np.zeros((0, DIMENSIONS), dtype=np.float32)

    def _call(self, texts, task, retries=4):
        body = {"requests": [{"model": f"models/{self.model}", "taskType": task, "outputDimensionality": DIMENSIONS,
                              "content": {"parts": [{"text": " ".join(t.split()[:MAX_WORDS]) or "-"}]}} for t in texts]}
        for attempt in range(retries + 1):
            try:
                r = self.session.post(API.format(model=self.model), params={"key": self._key}, json=body, timeout=30)
                if r.status_code == 200:
                    v = np.array([e["values"] for e in r.json()["embeddings"]], dtype=np.float32)
                    return v / np.linalg.norm(v, axis=1, keepdims=True)
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Embedding API error {r.status_code}: {r.text[:200]}")
            except (requests.Timeout, requests.ConnectionError):
                pass
            time.sleep(min(2 ** attempt, 16))
        raise RuntimeError("Embedding API unavailable after retries")

    def _get(self, keys):
        found = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                rows = self._db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part)
                found.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows})
        return found

    def _put(self, items):
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", [(k, v.tobytes()) for k, v in items.items()])
            self._db.commit()
