"""Offline quality monitoring (M5): re-check a sample of real logged answers for unsupported claims.

In production there is no reference answer, so the judge only checks groundedness: is every claim
in the answer supported by the passages that were shown to the model? Run it e.g. once a day:

    python scripts/quality_monitor.py --last 200 --sample 50
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragqa.config import FINAL_CONFIG, LOGS  # noqa: E402
from ragqa.data import load_chunks  # noqa: E402
from ragqa.judge import judge_answer  # noqa: E402
from ragqa.llm import GeminiClient  # noqa: E402

ALERT_THRESHOLD = 0.10   # M1 target: at most 10% of answers with unsupported claims

parser = argparse.ArgumentParser()
parser.add_argument("--log", default=str(LOGS / "requests.jsonl"))
parser.add_argument("--last", type=int, default=200, help="look at the last N answers")
parser.add_argument("--sample", type=int, default=50, help="how many of them to judge")
args = parser.parse_args()

records = [json.loads(l) for l in open(args.log) if l.strip()]
answers = [r for r in records if r["type"] == "answer" and not r["degraded"] and r["kind"] == "grounded"][-args.last:]
sample = random.Random(0).sample(answers, min(args.sample, len(answers)))
if not sample:
    sys.exit("No grounded answers in the log yet.")

chunks = load_chunks(FINAL_CONFIG.chunk_words).set_index("chunk_id")
client = GeminiClient()
flagged = []
for r in sample:
    passages = [dict(chunks.loc[c], chunk_id=c) for c in r["chunk_ids"] if c in chunks.index]
    verdict = judge_answer(client, r["question"], "(not available in production)", r["answer"], passages)
    if verdict["unsupported_claim"]:
        flagged.append({"question": r["question"], "answer": r["answer"], "reason": verdict["reason"]})

rate = len(flagged) / len(sample)
print(f"Checked {len(sample)} grounded answers: {rate:.0%} contain an unsupported claim "
      f"({'ALERT: above' if rate > ALERT_THRESHOLD else 'within'} the {ALERT_THRESHOLD:.0%} threshold)")
for f in flagged[:10]:
    print(f"- {f['question'][:80]}\n  answer: {f['answer'][:120]}\n  judge: {f['reason']}")
