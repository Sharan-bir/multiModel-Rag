"""
vector_store.py
----------------
Wraps Qdrant - the vector database where we store chunk embeddings
and search for the most relevant ones at query time.

WHY QDRANT?
- Open source, runs locally via Docker (free for portfolio projects)
- Has a generous free cloud tier if you want to deploy it
- Clean Python client with good filtering support (useful later when
  we add filters like "only search images" vs "only search text")

HOW SEARCH WORKS:
We store each chunk as a "point": (id, vector, payload).
- vector: the 384-dim embedding from EmbeddingService
- payload: metadata dict (text content, source document, page number)

At query time:
1. Embed the user's question into a vector
2. Ask Qdrant for the N points whose vectors are closest (cosine similarity)
   to the query vector
3. Return their payloads (the actual text + metadata)
"""

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from typing import List, Dict, Any
import uuid

from app.config import settings
from app.services.pdf_processor import TextChunk


class VectorStore:
    def __init__(self, url: str, collection_name: str, vector_dim: int, api_key: str = ""):
        # api_key is required for Qdrant Cloud, ignored for local Docker Qdrant.
        # Passing api_key="" to QdrantClient when connecting locally is harmless.
        self.client = QdrantClient(url=url, api_key=api_key or None)
        self.collection_name = collection_name
        self.vector_dim = vector_dim
        self._ensure_collection()

    def _ensure_collection(self):
        """Create the collection if it doesn't already exist.

        idempotent - safe to call every time the app starts.
        """
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=self.vector_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )

    def add_chunks(self, chunks: List[TextChunk], embeddings: List[List[float]]):
        """
        Insert chunks + their embeddings into Qdrant.

        Each chunk becomes one "point". We use a random UUID as the
        point ID (Qdrant requires IDs to be int or UUID).
        The full chunk text and metadata go into `payload` so we can
        retrieve and display them later without a separate database.
        """
        points = []
        for chunk, vector in zip(chunks, embeddings):
            points.append(
                qdrant_models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "source_document": chunk.source_document,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        # upsert = insert or update. Batches of 100 to avoid huge requests.
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i:i + batch_size],
            )

    def search(self, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        """
        Find the top_k chunks most semantically similar to query_vector.

        Returns a list of dicts with the chunk's text, metadata, and
        similarity score (higher = more relevant, since we use cosine
        distance and normalized vectors).
        """
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
        )

        return [
            {
                "text": hit.payload["text"],
                "source_document": hit.payload["source_document"],
                "page_number": hit.payload["page_number"],
                "score": hit.score,
            }
            for hit in results
        ]

    def collection_stats(self) -> Dict[str, Any]:
        """Return basic stats about the collection - useful for a health/debug endpoint."""
        info = self.client.get_collection(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "points_count": info.points_count,
            "vector_size": self.vector_dim,
        }

    def clear_collection(self):
        """Delete and recreate the collection - useful during development."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()


# Singleton instance
vector_store = VectorStore(
    url=settings.qdrant_url,
    collection_name=settings.qdrant_collection_name,
    vector_dim=settings.embedding_dim,
    api_key=settings.qdrant_api_key,
)
