"""Run an experiment end to end, compute the M1 metrics and append a row to the experiment log."""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from .config import EXPERIMENTS
from .judge import judge_answer
from .pipeline import RAGPipeline
from .text import word_overlap

GENERAL_PREFIX = "The product information doesn't say"   # prompt v3's label for general answers

RUNS = EXPERIMENTS / "runs"
LOG_FILE = EXPERIMENTS / "experiment_log.csv"
WORKERS = 8      # parallel API calls (network only, light on the laptop)


def evidence_recall(rows, threshold=0.5):
    """Evidence Recall@k: of the questions whose answer IS in the product's knowledge base
    (M2 overlap >= 50%), the share where the top-k passages also contain >= 50% of the answer's words."""
    answerable = rows[rows.answer_kb_overlap >= threshold]
    if answerable.evidence_overlap.isna().all():
        return np.nan
    return float((answerable.evidence_overlap >= threshold).mean())


def retrieval_recall(questions, retriever, ks=(1, 3, 5, 10), threshold=0.5, budget_words=None):
    """Retrieval-only evaluation (no LLM, so it can run on thousands of questions).

    budget_words: instead of the top-k passages, take passages in rank order until this many words.
    Use it to compare different chunk sizes fairly (longer passages always contain more words).
    """
    questions = questions[questions.answer_kb_overlap >= threshold]
    if hasattr(retriever, "prepare"):
        retriever.prepare(questions.asin.unique(), questions.question)
    hits = {k: [] for k in ks}
    for q in questions.itertuples(index=False):
        passages = retriever.search(q.question, q.asin, k=10_000 if budget_words else max(ks))
        if budget_words:
            words = " ".join(p["text"] for p in passages).split()[:budget_words]
            texts = {"budget": " ".join(words)}
        else:
            texts = {k: " ".join(p["text"] for p in passages[:k]) for k in ks}
        for k, text in texts.items():
            overlap = word_overlap(q.answer, text)
            hits.setdefault(k, []).append(overlap is not None and overlap >= threshold)
    return {(f"recall@{k}" if k != "budget" else f"recall@{budget_words}words"): float(np.mean(v))
            for k, v in hits.items() if v}


def summarise(rows):
    answered = rows[~rows.not_sure]
    yn = rows[rows.answer_type.isin(["Yes", "No"])]
    open_q = rows[rows.question_type == "open-ended"]
    ok = rows.correctness.isin(["correct", "partially_correct"])
    return {
        "n": len(rows),
        "evidence_recall": evidence_recall(rows),
        "yes_no_accuracy": float((yn.yes_no == yn.answer_type.str.lower()).mean()) if len(yn) else np.nan,
        "open_accuracy": float(ok[open_q.index].mean()) if len(open_q) else np.nan,
        "judged_accuracy": float(ok.mean()),
        "strict_accuracy": float((rows.correctness == "correct").mean()),
        "answered_accuracy": float(ok[answered.index].mean()) if len(answered) else np.nan,
        # share of ALL replies that contain at least one unsupported claim (headline number)
        "hallucination_rate": float(rows.unsupported_claim.astype(bool).mean()),
        # the same, only for replies presented as evidence-based
        "grounded_hallucination": float(answered.unsupported_claim.astype(bool).mean()) if len(answered) else np.nan,
        "coverage": float(1 - rows.not_sure.mean()),      # evidence-based (confident) replies
        "general_rate": float(rows.prediction.str.startswith(GENERAL_PREFIX).mean()),
        "latency_p50": float(rows.latency.quantile(0.5)),
        "latency_p95": float(rows.latency.quantile(0.95)),
        "input_tokens": float(rows.promptTokenCount.mean()),
        "output_tokens": float((rows.candidatesTokenCount + rows.thoughtsTokenCount).mean()),
        "degraded": int(rows.degraded.sum()),
    }


def run_experiment(name, questions, cfg, milestone, split, notes="", judge=True, log=True, pipeline=None):
    """Answer every question with one configuration, judge the answers, save everything."""
    pipe = pipeline or RAGPipeline(cfg)
    client = pipe.client
    if hasattr(pipe.retriever, "prepare"):
        pipe.retriever.prepare(questions.asin.unique(), questions.question)

    # 1. retrieval (fast, local)
    passages, retrieval_times = [], []
    for q in questions.itertuples(index=False):
        start = time.perf_counter()
        passages.append(pipe.retrieve(q.question, q.asin))
        retrieval_times.append(time.perf_counter() - start)

    # 2. generation (parallel API calls)
    with ThreadPoolExecutor(WORKERS) as ex:
        outputs = list(ex.map(lambda args: pipe.answer(args[0].question, args[0].asin, args[1]),
                              zip(questions.itertuples(index=False), passages)))

    # 3. judging (parallel API calls)
    def grade(args):
        q, out = args
        return judge_answer(client, q.question, q.answer, out["answer"], out["passages"])
    with ThreadPoolExecutor(WORKERS) as ex:
        verdicts = list(ex.map(grade, zip(questions.itertuples(index=False), outputs))) if judge else [{}] * len(outputs)

    rows = questions[["qid", "asin", "question", "question_type", "answer_type", "answer", "answer_kb_overlap"]].copy()
    rows = rows.rename(columns={"answer": "reference"}).reset_index(drop=True)
    rows["prediction"] = [o["answer"] for o in outputs]
    for col in ("yes_no", "not_sure", "degraded", "llm_latency", "cached"):
        rows[col] = [o.get(col) for o in outputs]
    rows["latency"] = [round(t + (o["llm_latency"] or 0), 3) for t, o in zip(retrieval_times, outputs)]
    for col in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount"):
        rows[col] = [o.get(col, 0) or 0 for o in outputs]
    rows["sources"] = [json.dumps(o["sources"]) for o in outputs]
    rows["chunk_ids"] = [json.dumps([p["chunk_id"] for p in o["passages"]]) for o in outputs]
    rows["evidence_overlap"] = [
        word_overlap(q.answer, " ".join(p["text"] for p in o["passages"])) if o["passages"] else None
        for q, o in zip(questions.itertuples(index=False), outputs)]
    rows["answer_kb_overlap"] = rows.answer_kb_overlap.astype(float)
    rows["evidence_overlap"] = rows.evidence_overlap.astype(float)
    for col in ("correctness", "unsupported_claim", "error_type", "reason"):
        rows[col] = [v.get(col) for v in verdicts]
    # an "I'm not sure" answer can never be wrong in a harmful way
    rows.loc[rows.not_sure, "unsupported_claim"] = rows.loc[rows.not_sure, "unsupported_claim"].fillna(False)

    summary = summarise(rows) if judge else {}
    run_id = f"{milestone}_{name}"
    RUNS.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(RUNS / f"{run_id}.parquet", index=False)
    if log:
        append_log(run_id, milestone, name, split, cfg, summary, notes)
    return rows, summary


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=EXPERIMENTS.parent).stdout.strip() or "n/a"
    except OSError:
        return "n/a"


def append_log(run_id, milestone, name, split, cfg, summary, notes):
    row = {"run_id": run_id, "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "milestone": milestone,
           "experiment": name, "split": split, **cfg.as_dict(),
           **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()},
           "git_commit": git_commit(), "notes": notes}
    log = pd.read_csv(LOG_FILE, dtype={"git_commit": str}) if LOG_FILE.exists() else pd.DataFrame()
    log = log[log.run_id != run_id] if len(log) else log     # re-running an experiment replaces its row
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(LOG_FILE, index=False)


def load_run(run_id):
    return pd.read_parquet(RUNS / f"{run_id}.parquet")
