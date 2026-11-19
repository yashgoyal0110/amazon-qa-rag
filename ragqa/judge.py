"""LLM-as-judge: Gemini 3.5 Flash grades the answers written by Gemini 3.8 Flash."""
from .config import JUDGE_MODEL
from .prompts import JUDGE_PROMPT, JUDGE_SCHEMA, format_evidence


def judge_answer(client, question, reference, answer, passages):
    prompt = JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        evidence=format_evidence(passages) if passages else "(none - the assistant answered without evidence)",
        answer=answer,
    )
    return client.generate(JUDGE_MODEL, prompt, schema=JUDGE_SCHEMA, thinking_level="low")["json"]
