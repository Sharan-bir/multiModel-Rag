"""
schemas.py
----------
Pydantic models defining the shape of API requests and responses.

Using explicit schemas gives us:
- Automatic request validation (FastAPI rejects malformed requests
  before our code even runs)
- Auto-generated OpenAPI docs at /docs
- Clear contracts for the frontend team (or future-you) to code against
"""

from pydantic import BaseModel, Field
from typing import List


class IngestResponse(BaseModel):
    filename: str
    pages_processed: int
    chunks_created: int
    message: str


class SourceChunk(BaseModel):
    """A single retrieved chunk shown to the user as a citation."""
    text: str
    source_document: str
    page_number: int
    score: float = Field(..., description="Cosine similarity score (0-1, higher = more relevant)")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    top_k: int | None = Field(None, description="Override default number of chunks to retrieve")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]


class HealthResponse(BaseModel):
    status: str
    collection_stats: dict
