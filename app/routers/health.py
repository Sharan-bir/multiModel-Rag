"""
health.py (router)
--------------------
Simple health-check and admin endpoints. Useful for:
- Confirming the app + Qdrant connection are working
- Checking how many chunks are currently indexed
- Clearing the collection during development/testing
"""

from fastapi import APIRouter
from app.schemas import HealthResponse
from app.services.vector_store import vector_store

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Returns app status and Qdrant collection stats."""
    stats = vector_store.collection_stats()
    return HealthResponse(status="ok", collection_stats=stats)


@router.delete("/admin/clear")
async def clear_collection():
    """
    Wipe all ingested documents. Useful while developing/testing
    so you can re-ingest with different chunking parameters.
    """
    vector_store.clear_collection()
    return {"message": "Collection cleared"}
