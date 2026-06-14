"""
main.py
-------
FastAPI application entrypoint. Wires together the routers and
configures CORS so the React frontend (running on a different port)
can call this API.

To run locally:
    uvicorn app.main:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive API docs.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import ingest, query, health

app = FastAPI(
    title="Multimodal Document Intelligence API",
    description="RAG system for querying technical PDFs (Phase 1: text-only RAG)",
    version="0.1.0",
)

# Allow the React dev server (default Vite port 5173, Next.js default 3000)
# to call this API. In production, replace "*" with your actual frontend URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(ingest.router)
app.include_router(query.router)


@app.get("/")
async def root():
    return {
        "message": "Multimodal Document Intelligence API - Phase 1 (Text RAG)",
        "docs": "/docs",
    }
