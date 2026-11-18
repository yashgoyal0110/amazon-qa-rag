"""The RAG pipeline: retrieve evidence for a product, then ask Gemini to answer from it."""
import time

from .config import RAGConfig
from .data import product_titles
from .llm import GeminiClient, LLMError
from .prompts import ANSWER_SCHEMA, answer_prompt
from .retrievers import make_retriever

NOT_SURE_FALLBACK = ("Sorry, I can't generate an answer right now. "
                     "Here are the most relevant parts of the product information and reviews.")


class RAGPipeline:
    def __init__(self, cfg=RAGConfig(), client=None):
        self.cfg = cfg
        self.retriever = make_retriever(cfg)
        self.client = client or GeminiClient()

    def retrieve(self, question, asin):
        return self.retriever.search(question, asin, k=self.cfg.k)

    def answer(self, question, asin, passages=None):
        """Answer one question about one product. Never raises on LLM failure: falls back instead."""
        start = time.perf_counter()
        if passages is None:
            passages = self.retrieve(question, asin)
        retrieval_time = time.perf_counter() - start
        title = product_titles().get(asin, "this product")
        prompt = answer_prompt(question, title, passages, self.cfg.prompt_version)

        try:
            out = self.client.generate(self.cfg.generator_model, prompt, schema=ANSWER_SCHEMA,
                                       thinking_level=self.cfg.thinking_level)
            reply = out["json"]
            result = {
                "answer": reply["answer"].strip(),
                "yes_no": reply["yes_no"],
                "not_sure": bool(reply["not_sure"]),
                "sources": [s for s in reply["sources"] if 1 <= s <= len(passages)],
                "degraded": False,
                "llm_latency": out["latency"],
                "cached": out["cached"],
                **out["usage"],
            }
        except (LLMError, ValueError, KeyError) as e:
            # Failure handling: never leave the customer with an error page.
            result = {
                "answer": NOT_SURE_FALLBACK if passages else "Sorry, I can't answer right now. Please try again shortly.",
                "yes_no": "none", "not_sure": True, "sources": list(range(1, min(3, len(passages)) + 1)),
                "degraded": True, "error": str(e)[:200], "llm_latency": None, "cached": False,
            }

        result["passages"] = passages
        result["retrieval_latency"] = round(retrieval_time, 4)
        result["latency"] = round(retrieval_time + (result["llm_latency"] or 0), 3)
        return result
