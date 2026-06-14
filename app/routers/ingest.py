"""
ingest.py (router)
-------------------
Handles uploading PDF documents and running them through the
ingestion pipeline: extract -> chunk -> embed -> store in Qdrant.
"""

import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import settings
from app.schemas import IngestResponse
from app.services.pdf_processor import process_pdf
from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store

router = APIRouter(prefix="/api/ingest", tags=["ingestion"])


@router.post("/pdf", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file. It will be:
    1. Saved temporarily to disk
    2. Parsed page-by-page with PyMuPDF
    3. Split into overlapping token-bounded chunks
    4. Embedded with sentence-transformers
    5. Stored in Qdrant with metadata (source filename, page number)

    Returns counts so you can confirm ingestion worked.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save uploaded file to a temp path - PyMuPDF needs a filesystem path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        chunks = process_pdf(
            pdf_path=tmp_path,
            source_document=file.filename,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in PDF (it may be a scanned/image-only PDF)",
            )

        # Embed all chunks in one batch call (much faster than one-by-one)
        texts = [chunk.text for chunk in chunks]
        embeddings = embedding_service.embed_texts(texts)

        # Store in Qdrant
        vector_store.add_chunks(chunks, embeddings)

        pages_processed = len(set(chunk.page_number for chunk in chunks))

        return IngestResponse(
            filename=file.filename,
            pages_processed=pages_processed,
            chunks_created=len(chunks),
            message=f"Successfully ingested '{file.filename}'",
        )

    finally:
        # Clean up temp file regardless of success/failure
        os.unlink(tmp_path)
