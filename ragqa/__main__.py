"""Ask one question from the terminal (model inference without the web app).

    python -m ragqa --asin B0000CEPC8 "Does it work with a Panasonic phone?" --strategy S3
"""
import argparse

from .config import RAGConfig
from .data import product_titles
from .pipeline import RAGPipeline
from .prompts import format_evidence

parser = argparse.ArgumentParser(description="Answer a customer question about one product.")
parser.add_argument("question")
parser.add_argument("--asin", required=True, help="product ID")
parser.add_argument("--strategy", default="S3", choices=["S0", "S1", "S2", "S3"])
parser.add_argument("--k", type=int, default=5)
args = parser.parse_args()

pipe = RAGPipeline(RAGConfig(strategy=args.strategy, k=args.k))
result = pipe.answer(args.question, args.asin)
print(f"Product : {product_titles().get(args.asin, args.asin)}")
print(f"Question: {args.question}\n")
print(f"Answer  : {result['answer']}")
print(f"yes/no={result['yes_no']}  not_sure={result['not_sure']}  latency={result['latency']}s\n")
if result["passages"]:
    print("Evidence:\n" + format_evidence(result["passages"]))
