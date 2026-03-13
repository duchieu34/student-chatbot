from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: three levels up from this file (app/core/config.py → root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── LLM ──────────────────────────────────────────────────────────────────
    # TODO: Add support for Anthropic, Google Gemini, or local GGUF models
    LLM_PROVIDER: str = "openai"          # "openai" | "ollama"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # ── Embeddings ───────────────────────────────────────────────────────────
    # paraphrase-multilingual-MiniLM-L12-v2 supports 50+ languages incl. Vietnamese
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # ── Chroma ───────────────────────────────────────────────────────────────
    CHROMA_DB_PATH: str = str(BASE_DIR / "data" / "chroma_db")
    CHROMA_COLLECTION: str = "university_docs"

    # ── RAG ──────────────────────────────────────────────────────────────────
    TOP_K: int = 4
    # Cosine similarity ∈ [0, 1]. Below this threshold → fallback answer.
    MIN_RELEVANCE_SCORE: float = 0.30

    # ── Data paths ───────────────────────────────────────────────────────────
    RAW_DATA_PATH: str = str(BASE_DIR / "data" / "raw")


settings = Settings()
