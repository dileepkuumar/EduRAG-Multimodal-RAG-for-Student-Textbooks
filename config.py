"""
Central configuration for EduRAG.

Every tunable value (model IDs, chunk sizes, retrieval k, storage paths, upload
limits) lives here and can be overridden from `.env` or environment variables.
Nothing secret is stored in code: the Gemini credentials are read by
`langchain-google-genai` directly from the environment (GOOGLE_API_KEY, or
GOOGLE_GENAI_USE_VERTEXAI + GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env once so both our settings and the Google SDK see the same values
# (same pattern as the reference utils.py).
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---------------- Models ----------------
    # Vision-capable Gemini model that writes the final answer.
    chat_model: str = "gemini-2.5-flash"
    # Cheaper vision model used during ingestion for figure captions and OCR.
    vision_model: str = "gemini-2.5-flash-lite"
    llm_temperature: float = 0.2
    llm_max_retries: int = 4

    # Embeddings: "google" (Gemini embeddings, default, like the reference
    # utils.py) or "local" (Sentence Transformers MiniLM, needs the
    # `local-embeddings` extra).
    embedding_provider: str = "google"
    embedding_model: str = "gemini-embedding-001"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Optional cross-encoder reranker (needs `local-embeddings` extra).
    # Empty string disables reranking.
    reranker_model: str = ""

    # ---------------- Storage ----------------
    data_dir: Path = PROJECT_ROOT / "data"
    database_dir: Path = PROJECT_ROOT / "database"

    # ---------------- Ingestion ----------------
    max_upload_mb: int = 100
    max_pages: int = 600
    # Chunk sizes are in (approximate) tokens, per the spec: 800-1000 / 100-150.
    chunk_size_tokens: int = 800
    chunk_overlap_tokens: int = 120
    page_render_dpi: int = 110       # page images used for display + fallback
    figure_render_dpi: int = 200     # cropped figures sent to Gemini
    max_figure_dimension: int = 1600  # same limit as the reference extract.py
    # A page with fewer extractable characters than this is treated as scanned.
    scanned_min_chars: int = 40
    # Seconds to wait between vision calls during ingestion (simple rate limit).
    vision_request_interval: float = 0.0

    # ---------------- Retrieval ----------------
    dense_k: int = 8
    sparse_k: int = 8
    dense_weight: float = 0.5        # EnsembleRetriever weights (RRF fusion)
    sparse_weight: float = 0.5
    final_k: int = 8                 # records passed to the LLM
    visual_k: int = 2                # extra image/table records searched separately
    max_images_in_prompt: int = 4
    max_context_chars: int = 14000
    history_turns: int = 4           # previous Q/A pairs sent with a follow-up

    # ---------------- App ----------------
    backend_url: str = "http://127.0.0.1:8000"

    # Derived paths -------------------------------------------------------
    @property
    def books_dir(self) -> Path:
        return self.data_dir / "books"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "books.json"

    @property
    def chroma_dir(self) -> Path:
        return self.database_dir / "chroma"

    @property
    def record_manager_url(self) -> str:
        return f"sqlite:///{self.database_dir / 'record_manager.db'}"

    @property
    def cache_dir(self) -> Path:
        return self.database_dir / "cache"

    @property
    def active_embedding_model(self) -> str:
        return (
            self.local_embedding_model
            if self.embedding_provider == "local"
            else self.embedding_model
        )

    def ensure_dirs(self) -> None:
        for path in (self.books_dir, self.chroma_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)


def credentials_configured() -> bool:
    """True if some Gemini credential is present (we never print its value)."""
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return True
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
    return use_vertex and bool(os.getenv("GOOGLE_CLOUD_PROJECT"))


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
