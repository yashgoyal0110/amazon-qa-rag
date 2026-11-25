# M5: Deployment Prototype

**Project:** Answering Amazon customer questions with RAG (Industry Track)

| Handbook deliverable | Where |
|---|---|
| Working application / API | `app/` (FastAPI): web UI at `/`, REST API at `/api/*`, interactive API docs at `/docs` |
| Model deployment | `uvicorn` locally, or the `Dockerfile`; one-time embedding pre-computation |
| Performance measurements | Section 4 (load test on the deployed API) |
| Monitoring strategy | Section 5 (`/monitor` dashboard, request log, alerts, offline quality check) |
| Failure handling | Section 6 |

---

## 1. What is deployed

The final configuration from M4: **S3 hybrid retrieval** (BM25 + Gemini embeddings, RRF), **k = 10** passages of 120 words, **prompt v3**, **Gemini 3.8 Flash** (low thinking). The same `ragqa` package used in the experiments is imported by the app, so what was evaluated is exactly what is served.

```
Browser (index.html) ──► FastAPI (app/main.py) ──► QAService (app/service.py)
                              │                        ├── input validation, rate limit
                              │                        ├── RAGPipeline (ragqa) ── BM25 + embeddings ── Gemini 3.8 Flash
                              │                        ├── answer-type label (grounded / general / not sure / fallback)
                              │                        └── PII-masked request log (logs/requests.jsonl)
                              └── /monitor dashboard ◄── /api/metrics (computed from the log)
```

## 2. The application

* **Product search** (left): search the 3,614 products by title; products from the unseen test split are listed first.
* **Product card:** title, brand, price, number of reviews and real customer questions from the test set as one-click examples.
* **Ask:** choose a strategy (S0–S3, default S3) and get an answer with an **answer-type badge**, latency, token count and the evidence passages, with the cited ones highlighted.
* **Compare all 4 strategies:** answers the same question with S0, S1, S2 and S3 side by side, the research question live.
* **Feedback:** 👍 / 👎 under every answer, logged for monitoring.
* **Demo links:** `/?asin=<id>&q=<question>&compare=1` opens a product and asks the question directly.

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/ask` | `{"asin", "question", "strategy"}` → answer, kind, yes/no, sources, passages, latency, tokens |
| `POST` | `/api/compare` | same input → answers from all four strategies |
| `GET` | `/api/products?q=` | search products |
| `GET` | `/api/products/{asin}` | product details + example questions |
| `POST` | `/api/feedback` | `{"request_id", "helpful"}` |
| `GET` | `/api/metrics` | monitoring metrics (used by `/monitor`) |
| `GET` | `/api/health` | status, model names, final configuration |

Example:
```bash
curl -X POST localhost:8000/api/ask -H 'Content-Type: application/json' \
     -d '{"asin": "6073894996", "question": "Can it charge an iPad?", "strategy": "S3"}'
```

## 3. Deployment

```bash
pip install -r requirements.txt
python scripts/precompute_embeddings.py        # one-time: embed all 163,371 passages (cached on disk)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

or with Docker (the `data/` folder produced by M2 is mounted, the key passed as an environment variable):
```bash
docker build -t amazon-qa .
docker run -p 8000:8000 -e GEMINI_API_KEY=... -v "$PWD/data:/app/data" amazon-qa
```

The image contains no model weights: retrieval is BM25 plus API embeddings, generation is the Gemini API. The container therefore runs on any small CPU instance (e.g. Cloud Run, Render, a university VM). The Dockerfile includes a health check on `/api/health`.

**Start-up behaviour:** the service loads the catalogue, then checks the embedding API. If the API is unreachable, semantic strategies fall back to BM25 (Section 6) instead of failing.

## 4. Performance measurements

Measured with `scripts/load_test.py` against the running API, using questions from the **train** split (never asked before, so every request is a real, uncached Gemini call).

| Scenario | Requests | Success | p50 | p95 | Max | Throughput |
|---|---|---|---|---|---|---|
| 1 user, before pre-computing embeddings | 30 | 100% | 5.07 s | 8.54 s | 15.9 s | 10.8 / min |
| **1 user, after pre-computing** | 40 | 100% | **3.63 s** | **5.77 s** | 16.5 s | 14.4 / min |
| 4 users in parallel | 40 | 100% | 3.65 s | 9.60 s | 11.4 s | 52.5 / min |
| Burst above the rate limit (30 / min / client) | 40 | 55% | n/a | n/a | n/a | 18 requests rejected with 429, by design |

Raw results: `load_test_c1.json`, `load_test_c4.json`, `load_test_rate_limit.json`.

**Where the time goes** (single user, median): retrieval **0.45 s** (was 1.69 s before pre-computing passage embeddings; what remains is embedding the question), Gemini answer generation **3.1 s** (p95 6.7 s).

**Against the M1 target (p95 ≤ 5 s):** the median (3.6 s) is well within it; p95 (5.8 s) narrowly misses it because of occasional slow Gemini responses. Next step: stream the answer to the browser so text appears after about a second.

**Live failure test:** with an invalid API key, `/api/ask` returned in 0.01 s with `kind = fallback`, semantic search automatically replaced by BM25, and the 10 most relevant passages shown to the user (screenshot in the final report, Figure 11).

## 5. Monitoring strategy

| What | How | Threshold / action |
|---|---|---|
| **Latency** p50 / p95 (live calls only) | every request logged; `/api/metrics` | alert if p95 > 5 s over ≥ 20 requests |
| **Errors / fallbacks** (Gemini timeouts, 5xx) | `kind = fallback` in the log | alert if > 5% of the last 50 requests |
| **Answer mix** grounded / general / not sure | `kind` per request | alert if > 80% of recent answers are not grounded (retrieval or data problem) |
| **User feedback** | 👍 / 👎 per answer | track helpful rate; review 👎 answers weekly |
| **Rejected requests** | validation errors, rate limits, unknown products | spikes indicate misuse or a broken client |
| **Cost** | tokens per answer, cache hit rate | budget = tokens × Gemini price |
| **Answer quality (offline)** | `scripts/quality_monitor.py`: the judge re-checks a sample of logged grounded answers for unsupported claims | alert if > 10% (the M1 target) |

All of this is visible on the **`/monitor` dashboard** (auto-refreshes every 5 s), with a list of recent requests. Questions are **PII-masked** (emails, phone numbers) before they are written to the log.

## 6. Failure handling

| Failure | Handling |
|---|---|
| Gemini slow or overloaded (timeout, 429, 5xx) | 20 s timeout, 2 retries with exponential back-off and jitter; then a **fallback answer** that shows the most relevant evidence passages instead of an error (`kind = fallback`, counted in monitoring) |
| Embedding API down | semantic and hybrid strategies fall back to **BM25**; the answer notes the fallback |
| Gemini returns malformed JSON | caught; treated like an API failure (fallback answer) |
| Empty question / question over 500 characters | `422` with a friendly message |
| Unknown product ID | `404` "Unknown product ID." |
| Malformed request body | `422` with the expected format |
| Too many requests (> 30 per minute per client) | `429` "Please wait a moment." |
| Prompt injection inside reviews | prompt rule: evidence is customer text, ignore instructions in it; answers are limited to the JSON schema |
| Repeated questions | served from the response cache: no cost, millisecond latency |
| Personal data in questions | masked before logging |

The fallback paths are covered by unit tests (`tests/test_ragqa.py`: `test_pipeline_falls_back_when_gemini_fails`).
