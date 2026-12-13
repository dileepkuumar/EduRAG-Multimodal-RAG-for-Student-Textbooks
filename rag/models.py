"""
Model factories (same style as the reference utils.py).

`ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings` pick up credentials
from the environment by themselves: GOOGLE_API_KEY for the Gemini Developer
API, or GOOGLE_GENAI_USE_VERTEXAI=true + GOOGLE_CLOUD_PROJECT for Vertex AI.
So no key is ever passed around in our code.
"""

from __future__ import annotations

import re

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from config import Settings


def get_model_from_gcp(model_name: str, settings: Settings) -> BaseChatModel:
    """Vision-capable Gemini chat model (used for answers, captions and OCR)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=settings.llm_temperature,
        max_retries=settings.llm_max_retries,   # retries 429 / 5xx with backoff
    )


def get_base_embeddings(settings: Settings) -> Embeddings:
    """Raw embedding model chosen by EMBEDDING_PROVIDER."""
    if settings.embedding_provider == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:  # optional extra not installed
            raise RuntimeError(
                "EMBEDDING_PROVIDER=local needs: uv sync --extra local-embeddings") from exc
        return HuggingFaceEmbeddings(model_name=settings.local_embedding_model)
    if settings.embedding_provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")


def with_embedding_cache(base: Embeddings, settings: Settings, namespace: str) -> Embeddings:
    """
    Cache document embeddings on disk (spec: "cache embeddings"). Re-indexing a
    book after a crash or a deletion+re-upload does not call the API again.
    """
    store = LocalFileStore(str(settings.cache_dir / "embeddings"))
    return CacheBackedEmbeddings.from_bytes_store(
        base, store, namespace=namespace, key_encoder="sha256")


def embedding_namespace(settings: Settings) -> str:
    """Short, filesystem/Chroma-safe name for the active embedding model."""
    raw = f"{settings.embedding_provider}_{settings.active_embedding_model}"
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)[:50]
