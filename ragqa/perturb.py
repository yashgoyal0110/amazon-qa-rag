"""Robustness test: the same questions, written the way real customers type."""
import random
import re

from .config import PARAPHRASE_MODEL
from .prompts import PARAPHRASE_PROMPT


def add_typos(question, rate=0.15, seed=0):
    """Swap, drop or double a letter in ~15% of the longer words. Deterministic for a given seed."""
    rng = random.Random(seed)
    words = question.split()
    for i, w in enumerate(words):
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            j = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "drop", "double"])
            if op == "swap":
                w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            elif op == "drop":
                w = w[:j] + w[j + 1:]
            else:
                w = w[:j] + w[j] + w[j:]
            words[i] = w
    return " ".join(words)


SLANG = {"you": "u", "are": "r", "your": "ur", "please": "pls", "with": "w/", "for": "4",
         "to": "2", "anyone": "any1", "know": "kno", "thanks": "thx", "because": "cuz"}


def casual(question):
    """Lowercase, no punctuation, text-message style ("will this work w/ my s4")."""
    words = re.sub(r"[^\w\s/.-]", "", question.lower()).replace("?", "").split()
    return " ".join(SLANG.get(w, w) for w in words)


def paraphrase(client, question):
    return client.generate(PARAPHRASE_MODEL, PARAPHRASE_PROMPT.format(question=question),
                           thinking_level="low")["text"].strip()
