"""
query.py (router)
-------------------
Handles the actual RAG question-answering flow:
1. Embed the user's question
2. Search Qdrant for the most relevant chunks
3. Pass question + chunks to the LLM
4. Return the answer along with the sources used (for citations
   and for the evaluation harness in Phase 5)
"""

from fastapi import APIRouter

from app.config import settings
from app.schemas import QueryRequest, QueryResponse, SourceChunk
from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store
from app.services.llm_service import llm_service

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Ask a question about the ingested documents.

    Flow:
    1. embed the question text
    2. retrieve top_k similar chunks from Qdrant
    3. send question + chunks to the LLM for a grounded answer
    4. return answer + the source chunks (so the UI can show citations)
    """
    top_k = request.top_k or settings.top_k_results

    # Step 1: embed the question
    query_vector = embedding_service.embed_query(request.question)

    # Step 2: retrieve relevant chunks
    retrieved_chunks = vector_store.search(query_vector, top_k=top_k)

    # Step 3: generate grounded answer
    if not retrieved_chunks:
        answer = (
            "I don't have any documents to search yet. "
            "Please upload a PDF first via /api/ingest/pdf."
        )
    else:
        answer = llm_service.generate_answer(request.question, retrieved_chunks)

    # Step 4: format response with sources for citation display
    sources = [
        SourceChunk(
            text=chunk["text"],
            source_document=chunk["source_document"],
            page_number=chunk["page_number"],
            score=chunk["score"],
        )
        for chunk in retrieved_chunks
    ]

    return QueryResponse(question=request.question, answer=answer, sources=sources)
