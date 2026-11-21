"""All settings in one place, so every experiment is easy to reproduce."""
import os
from dataclasses import dataclass, asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "cache"
EXPERIMENTS = ROOT / "experiments"
LOGS = ROOT / "logs"

GENERATOR_MODEL = "gemini-3.8-flash"   # writes the answers
JUDGE_MODEL = "gemini-3.5-flash"       # grades the answers (a different model, so no self-grading)
PARAPHRASE_MODEL = "gemini-3.5-flash"  # rewrites questions for the robustness test

SEED = 42


def gemini_api_key():
    """Read GEMINI_API_KEY from the environment or from the project's .env file."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("GEMINI_API_KEY not found. Put it in .env as GEMINI_API_KEY=...")


@dataclass(frozen=True)
class RAGConfig:
    """One experiment = one RAGConfig. Changing a field = a new experiment."""
    strategy: str = "S1"                 # S0 none | S1 BM25 | S2 semantic | S3 hybrid
    k: int = 5                           # passages given to the LLM
    chunk_words: int = 120               # long reviews/descriptions are split into chunks of this size (0 = no split)
    embedding_model: str = "gemini-embedding-001"
    prompt_version: str = "v1"
    generator_model: str = GENERATOR_MODEL
    thinking_level: str = "low"

    def with_(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        return asdict(self)


# The configuration chosen in M4 (used by the web app and the final test).
FINAL_CONFIG = RAGConfig(strategy="S3", k=10, prompt_version="v3")

STRATEGY_NAMES = {
    "S0": "No retrieval",
    "S1": "BM25 (keyword)",
    "S2": "Semantic (embeddings)",
    "S3": "Hybrid (BM25 + semantic)",
}
