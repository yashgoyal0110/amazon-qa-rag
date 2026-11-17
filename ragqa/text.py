"""Small text helpers shared by retrieval, metrics and the app."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase word tokens for BM25. Keeps short model names like 's4' or 'v2'."""
    return [w for w in TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]


def content_words(text):
    """Same definition as in M2: lowercase words longer than 2 letters, without stop words."""
    return [w for w in TOKEN.findall(str(text).lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS]


def word_overlap(answer, evidence_text):
    """Share of the answer's content words that also appear in the evidence (None if the answer is too short)."""
    words = set(content_words(answer))
    if len(words) < 3:
        return None
    return len(words & set(content_words(evidence_text))) / len(words)


PII_PATTERNS = {
    "[EMAIL]": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE),
    "[PHONE]": re.compile(r"(?<!\d)(?:\+?1[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
}


def mask_pii(text):
    """Mask emails and phone numbers (same patterns as M2). Used before logging user questions."""
    for tag, pattern in PII_PATTERNS.items():
        text = pattern.sub(tag, text)
    return text
