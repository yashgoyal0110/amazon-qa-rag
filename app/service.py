"""Everything the web app needs: product lookup, answering, logging and monitoring metrics."""
import json
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone

import numpy as np

from ragqa.config import FINAL_CONFIG, LOGS
from ragqa.evaluate import GENERAL_PREFIX
from ragqa.data import chunks_by_product, load_kb, load_split, product_titles
from ragqa.llm import GeminiClient
from ragqa.pipeline import RAGPipeline
from ragqa.text import mask_pii

MAX_QUESTION_CHARS = 500
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", 30))   # per client IP


def answer_kind(result):
    """How the UI labels an answer."""
    if result["degraded"]:
        return "fallback"         # Gemini unavailable: we show evidence only
    if not result["passages"]:
        return "no_evidence"      # S0: the model's own knowledge, nothing to check it against
    if not result["not_sure"]:
        return "grounded"         # backed by the product page / reviews
    if result["answer"].startswith(GENERAL_PREFIX):
        return "general"          # clearly labelled general guidance
    return "not_sure"


class QAService:
    def __init__(self, log_file=LOGS / "requests.jsonl"):
        # Shorter timeout and fewer retries than in experiments: a shopper should not wait 60 s.
        self.client = GeminiClient(timeout=20, max_retries=2)
        self.pipelines = {s: RAGPipeline(FINAL_CONFIG.with_(strategy=s), self.client)
                          for s in ("S0", "S1", "S2", "S3")}
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._calls = defaultdict(deque)       # client ip -> request times (rate limiting)
        self.started = time.time()
        self._build_catalogue()
        self._warm_up()

    def _warm_up(self):
        """Build the passage index and check the embedding API at start-up
        (the app still works with BM25 if the API is down, see ask())."""
        chunks_by_product(FINAL_CONFIG.chunk_words)
        try:
            self.pipelines["S2"].retriever.embedder.embed(["warm up"], task="RETRIEVAL_QUERY")
        except Exception as e:
            print(f"Warning: embedding API unavailable ({e}); semantic strategies will fall back to BM25.")

    # ---------- products ----------
    def _build_catalogue(self):
        kb = load_kb()
        titles = product_titles()
        info = kb[kb.source == "product_info"].set_index("asin").text
        reviews = kb[kb.source == "review"].groupby("asin").size()
        test = load_split("test")
        examples = test.groupby("asin").question.apply(lambda s: list(s.head(4)))
        self.products = {}
        for asin, title in titles.items():
            lines = dict(l.split(": ", 1) for l in info[asin].split("\n") if ": " in l)
            self.products[asin] = {
                "asin": asin, "title": title, "brand": lines.get("Brand", ""), "price": lines.get("Price", ""),
                "reviews": int(reviews.get(asin, 0)), "examples": examples.get(asin, []),
            }
        # products from the test split first: their questions were never used for tuning
        self.featured = [a for a in examples.index if a in self.products][:400]

    def search_products(self, query="", limit=20):
        words = query.lower().split()
        pool = self.featured if not words else self.products
        hits = [self.products[a] for a in pool if all(w in self.products[a]["title"].lower() for w in words)]
        return hits[:limit]

    # ---------- answering ----------
    def check_rate_limit(self, client_ip):
        now = time.time()
        with self._lock:
            calls = self._calls[client_ip]
            while calls and now - calls[0] > 60:
                calls.popleft()
            if len(calls) >= RATE_LIMIT_PER_MINUTE:
                return False
            calls.append(now)
            return True

    def ask(self, asin, question, strategy="S3"):
        pipe = self.pipelines[strategy]
        try:
            result = pipe.answer(question, asin)
        except Exception as e:                        # e.g. the embedding model failed to load
            if strategy in ("S2", "S3"):
                result = self.pipelines["S1"].answer(question, asin)   # fall back to keyword search
                result["fallback_retriever"] = f"S1 (semantic search failed: {type(e).__name__})"
            else:
                raise
        request_id = uuid.uuid4().hex[:12]
        response = {
            "request_id": request_id,
            "strategy": strategy,
            "kind": answer_kind(result),
            "answer": result["answer"],
            "yes_no": result["yes_no"],
            "sources": result["sources"],
            "passages": [{"n": i, "source": p["source"], "rating": None if p["rating"] != p["rating"] else p["rating"],
                          "text": p["text"], "doc_id": p["doc_id"]} for i, p in enumerate(result["passages"], 1)],
            "latency": result["latency"],
            "retrieval_latency": result["retrieval_latency"],
            "cached": result.get("cached", False),
            "tokens": result.get("promptTokenCount", 0) + result.get("candidatesTokenCount", 0),
            "fallback_retriever": result.get("fallback_retriever"),
        }
        self._log({"type": "answer", "request_id": request_id, "asin": asin, "strategy": strategy,
                   "question": mask_pii(question), "answer": result["answer"], "kind": response["kind"],
                   "latency": result["latency"], "retrieval_latency": result["retrieval_latency"],
                   "cached": response["cached"], "tokens": response["tokens"],
                   "degraded": result["degraded"], "error": result.get("error"),
                   "chunk_ids": [p["chunk_id"] for p in result["passages"]]})
        return response

    def feedback(self, request_id, helpful):
        self._log({"type": "feedback", "request_id": request_id, "helpful": bool(helpful)})

    def log_error(self, path, status, detail):
        self._log({"type": "error", "path": path, "status": status, "detail": str(detail)[:200]})

    # ---------- monitoring ----------
    def _log(self, record):
        record["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, open(self.log_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def read_log(self):
        if not self.log_file.exists():
            return []
        with open(self.log_file) as f:
            return [json.loads(line) for line in f if line.strip()]

    def metrics(self, last_n=500):
        records = self.read_log()
        answers = [r for r in records if r["type"] == "answer"][-last_n:]
        feedback = [r for r in records if r["type"] == "feedback"]
        errors = [r for r in records if r["type"] == "error"]
        live = [a["latency"] for a in answers if not a["cached"]]

        def share(kind):
            return round(float(np.mean([a["kind"] == kind for a in answers])), 3) if answers else None

        return {
            "uptime_minutes": round((time.time() - self.started) / 60, 1),
            "requests": len(answers),
            "latency_p50": round(float(np.percentile(live, 50)), 2) if live else None,
            "latency_p95": round(float(np.percentile(live, 95)), 2) if live else None,
            "cache_hit_rate": round(float(np.mean([a["cached"] for a in answers])), 3) if answers else None,
            "grounded_rate": share("grounded"),
            "general_rate": share("general"),
            "no_evidence_rate": share("no_evidence"),
            "not_sure_rate": share("not_sure"),
            "fallback_rate": share("fallback"),
            "client_errors": len(errors),
            "helpful_rate": round(float(np.mean([f["helpful"] for f in feedback])), 3) if feedback else None,
            "feedback_count": len(feedback),
            "by_strategy": {s: sum(a["strategy"] == s for a in answers) for s in ("S0", "S1", "S2", "S3")},
            "avg_tokens": round(float(np.mean([a["tokens"] for a in answers])), 0) if answers else None,
            "alerts": self._alerts(answers, live),
            "recent": [{k: a[k] for k in ("time", "strategy", "question", "kind", "latency")} for a in answers[-12:]][::-1],
        }

    @staticmethod
    def _alerts(answers, live):
        """Simple alert rules from the monitoring strategy (thresholds come from the M1 targets)."""
        alerts = []
        if len(live) >= 20 and np.percentile(live, 95) > 5:
            alerts.append("p95 latency above 5 s target")
        recent = answers[-50:]
        if len(recent) >= 20:
            if np.mean([a["kind"] == "fallback" for a in recent]) > 0.05:
                alerts.append("more than 5% fallback answers (Gemini errors) in the last 50 requests")
            if np.mean([a["kind"] in ("not_sure", "general") for a in recent]) > 0.8:
                alerts.append("more than 80% of recent answers not grounded: check retrieval / data")
        return alerts
