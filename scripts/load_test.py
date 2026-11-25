"""Measure the deployed API's real performance (M5).

Sends questions from the TRAIN split (never used in evaluation, so they are not in the cache)
to a running server and reports latency percentiles, throughput and errors.

    uvicorn app.main:app --port 8000          # in one terminal
    python scripts/load_test.py --n 40 --concurrency 1
    python scripts/load_test.py --n 40 --concurrency 4
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragqa.data import sample_questions  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8000")
parser.add_argument("--n", type=int, default=40)
parser.add_argument("--concurrency", type=int, default=1)
parser.add_argument("--strategy", default="S3")
parser.add_argument("--seed", type=int, default=5)
parser.add_argument("--out", default=None, help="optional JSON file for the results")
args = parser.parse_args()

questions = sample_questions("train", args.n, seed=args.seed)


def ask(q):
    start = time.perf_counter()
    try:
        r = requests.post(f"{args.url}/api/ask", json={"asin": q.asin, "question": q.question, "strategy": args.strategy},
                          timeout=60)
        body = r.json()
        return {"ok": r.status_code == 200, "status": r.status_code, "wall": time.perf_counter() - start,
                "server": body.get("latency"), "retrieval": body.get("retrieval_latency"), "kind": body.get("kind")}
    except requests.RequestException as e:
        return {"ok": False, "status": type(e).__name__, "wall": time.perf_counter() - start}


start = time.perf_counter()
with ThreadPoolExecutor(args.concurrency) as ex:
    results = list(ex.map(ask, questions.itertuples(index=False)))
total = time.perf_counter() - start

ok = [r for r in results if r["ok"]]
wall = np.array([r["wall"] for r in ok])
summary = {
    "strategy": args.strategy, "requests": len(results), "concurrency": args.concurrency,
    "success_rate": round(len(ok) / len(results), 3),
    "latency_p50": round(float(np.percentile(wall, 50)), 2), "latency_p95": round(float(np.percentile(wall, 95)), 2),
    "latency_max": round(float(wall.max()), 2),
    "retrieval_ms_p50": round(1000 * float(np.median([r["retrieval"] for r in ok])), 1),
    "throughput_per_min": round(60 * len(ok) / total, 1),
    "answer_kinds": {k: sum(r["kind"] == k for r in ok) for k in ("grounded", "general", "not_sure", "fallback")},
    "errors": [r["status"] for r in results if not r["ok"]],
}
print(json.dumps(summary, indent=2))
if args.out:
    Path(args.out).write_text(json.dumps(summary, indent=2))
