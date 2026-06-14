"""
embedding_service.py
---------------------
Wraps the sentence-transformers model that converts text into vectors
("embeddings"). These vectors capture semantic meaning - texts with
similar meaning end up as nearby vectors in high-dimensional space.

WHY all-MiniLM-L6-v2?
- Only ~80MB, runs fast on CPU (important since we don't have a GPU
  in most free/portfolio environments)
- 384-dimensional output (small footprint in Qdrant)
- Good quality/speed tradeoff, widely used as a baseline in RAG tutorials
  and papers - so it's a defensible, explainable choice in interviews

We load the model ONCE as a module-level singleton, because loading
it repeatedly (e.g. on every request) is slow and wasteful.
"""

from sentence_transformers import SentenceTransformer
from typing import List
from app.config import settings


class EmbeddingService:
    def __init__(self, model_name: str):
        # This downloads the model on first run (cached afterwards)
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Convert a list of strings into a list of embedding vectors.

        Batch processing (passing a list) is significantly faster than
        calling embed_texts() once per string, because the model can
        process multiple inputs in parallel.
        """
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # normalize so cosine similarity == dot product
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Convenience method for embedding a single search query."""
        return self.embed_texts([query])[0]


# Singleton instance, created once at import time
embedding_service = EmbeddingService(settings.embedding_model)
