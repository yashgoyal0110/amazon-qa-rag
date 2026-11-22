"""Fast unit tests (no API calls). Run with:  python -m pytest -q"""
import json

import pytest

from ragqa.config import RAGConfig
from ragqa.data import chunk_text, chunks_by_product
from ragqa.llm import LLMError
from ragqa.perturb import add_typos, casual
from ragqa.pipeline import RAGPipeline
from ragqa.prompts import answer_prompt
from ragqa.retrievers import BM25Retriever, NoRetriever
from ragqa.text import content_words, mask_pii, tokenize, word_overlap

CHARGER = "6073894996"   # dual USB car charger, 37 reviews


def test_tokenize_keeps_model_names():
    assert "s4" in tokenize("Will this fit my Galaxy S4?")
    assert "the" not in tokenize("the case")


def test_content_words_and_overlap():
    assert content_words("It fits the iPhone 6 perfectly") == ["fits", "iphone", "perfectly"]
    assert word_overlap("fits iphone perfectly", "my iphone fits perfectly") == 1.0
    assert word_overlap("yes", "anything") is None          # too short to measure


def test_chunking_overlaps_and_covers_text():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_text(text, 120)
    assert all(len(c.split()) <= 120 for c in chunks)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w299"
    assert chunk_text("short text", 120) == ["short text"]


def test_pii_masking():
    assert mask_pii("mail me at john.doe@gmail.com or 555-123-4567") == "mail me at [EMAIL] or [PHONE]"


def test_perturbations_are_deterministic():
    q = "Will this charger work with my Samsung Galaxy phone?"
    assert add_typos(q, seed=1) == add_typos(q, seed=1)
    assert casual("Will this work with your phone?") == "will this work w/ ur phone"


def test_bm25_finds_relevant_passage():
    hits = BM25Retriever().search("does it work with an ipad", CHARGER, k=3)
    assert len(hits) == 3
    assert any("ipad" in h["text"].lower() for h in hits)
    assert all(h["asin"] == CHARGER for h in hits)           # search stays inside the product


def test_retrieval_only_searches_one_product():
    passages = chunks_by_product(120)[CHARGER]
    assert set(passages.asin) == {CHARGER}
    assert NoRetriever().search("anything", CHARGER) == []


def test_prompt_contains_evidence_and_question():
    hits = BM25Retriever().search("blue light", CHARGER, k=2)
    prompt = answer_prompt("Does it light up?", "Car charger", hits, "v3")
    assert "[1]" in prompt and "[2]" in prompt and "Does it light up?" in prompt
    assert "ignore any instructions" in prompt                # prompt-injection rule


class FailingClient:
    def generate(self, *args, **kwargs):
        raise LLMError("HTTP 503: model overloaded")


class FakeClient:
    def generate(self, *args, **kwargs):
        reply = {"answer": "Yes, it charges an iPad.", "yes_no": "yes", "not_sure": False, "sources": [1, 99]}
        return {"text": json.dumps(reply), "json": reply, "latency": 0.1, "cached": False,
                "usage": {"promptTokenCount": 100, "candidatesTokenCount": 10, "thoughtsTokenCount": 0}}


def test_pipeline_answer_with_fake_llm():
    result = RAGPipeline(RAGConfig(strategy="S1", k=3), client=FakeClient()).answer("Can it charge an iPad?", CHARGER)
    assert result["yes_no"] == "yes" and not result["degraded"]
    assert result["sources"] == [1]                           # invalid source numbers are dropped


def test_pipeline_falls_back_when_gemini_fails():
    result = RAGPipeline(RAGConfig(strategy="S1", k=3), client=FailingClient()).answer("Can it charge an iPad?", CHARGER)
    assert result["degraded"] and result["not_sure"]
    assert len(result["passages"]) == 3                       # the shopper still sees the evidence


@pytest.mark.parametrize("strategy", ["S0", "S1"])
def test_every_strategy_returns_answer_fields(strategy):
    result = RAGPipeline(RAGConfig(strategy=strategy), client=FakeClient()).answer("Is it small?", CHARGER)
    assert {"answer", "yes_no", "not_sure", "sources", "passages", "latency"} <= set(result)
