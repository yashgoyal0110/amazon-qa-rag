"""Minimal Gemini client: retries, timeouts, JSON output and an on-disk cache.

The cache means an experiment can be re-run for free and gives exactly the same numbers.
"""
import hashlib
import json
import random
import sqlite3
import threading
import time

import requests

from .config import CACHE, gemini_api_key

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when Gemini cannot be reached after all retries."""


class GeminiClient:
    def __init__(self, cache_path=CACHE / "llm_cache.sqlite", timeout=40, max_retries=4, use_cache=True):
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cache = use_cache
        self.session = requests.Session()
        self._key = gemini_api_key()
        self._lock = threading.Lock()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    def generate(self, model, prompt, schema=None, thinking_level="low", system=None):
        """Return {'text', 'json', 'usage', 'latency', 'cached'}."""
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": thinking_level}},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if schema:
            body["generationConfig"]["responseMimeType"] = "application/json"
            body["generationConfig"]["responseSchema"] = schema

        key = hashlib.sha256(json.dumps([model, body], sort_keys=True).encode()).hexdigest()
        if self.use_cache:
            hit = self._get(key)
            if hit:
                return {**hit, "cached": True}

        result = self._call_with_retries(model, body)
        if schema:
            result["json"] = json.loads(result["text"])
        self._put(key, result)
        return {**result, "cached": False}

    def _call_with_retries(self, model, body):
        last_error = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                r = self.session.post(API.format(model=model), params={"key": self._key},
                                      json=body, timeout=self.timeout)
                if r.status_code == 200:
                    data = r.json()
                    parts = data["candidates"][0]["content"].get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    usage = data.get("usageMetadata", {})
                    return {
                        "text": text,
                        "usage": {k: usage.get(k, 0) for k in
                                  ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")},
                        "latency": round(time.perf_counter() - start, 3),
                    }
                last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:
                    break
            except (requests.Timeout, requests.ConnectionError, KeyError, IndexError) as e:
                last_error = f"{type(e).__name__}: {e}"
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 16) + random.random())   # exponential back-off with jitter
        raise LLMError(last_error)

    def _get(self, key):
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _put(self, key, value):
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()
