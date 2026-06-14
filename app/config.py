"""
config.py
----------
Central configuration for the app. Uses pydantic-settings to load
values from environment variables / .env file.

Why this pattern?
- Keeps secrets (API keys) out of code
- Makes it easy to change settings (chunk size, model names) without
  touching application logic
- Type-validated: if QDRANT_URL is missing, you get a clear error at
  startup instead of a confusing failure mid-request
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- Groq LLM settings ---
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # --- Qdrant vector database settings ---
    # For Qdrant Cloud: qdrant_url looks like
    # "https://xxxx.region.gcp.cloud.qdrant.io" and qdrant_api_key is required.
    # For local Docker Qdrant: qdrant_url = "http://localhost:6333" and
    # qdrant_api_key can be left empty.
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "document_chunks"

    # --- Embedding model ---
    # all-MiniLM-L6-v2 produces 384-dimensional embeddings.
    # It's small, fast, and runs on CPU - good for a portfolio project.
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # --- Chunking parameters ---
    # CHUNK_SIZE is measured in tokens (not characters).
    # 512 tokens ~ roughly one paragraph or short section.
    chunk_size: int = 512
    # Overlap helps preserve context across chunk boundaries -
    # e.g. a sentence split between two chunks still appears whole
    # in at least one of them.
    chunk_overlap: int = 50

    # --- Retrieval ---
    top_k_results: int = 5

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton instance - import this everywhere instead of creating new Settings()
settings = Settings()
