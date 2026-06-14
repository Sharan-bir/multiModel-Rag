# Text RAG

End-to-end pipeline: **Upload PDF → extract text → chunk → embed →
store in Qdrant → ask questions → get grounded answers with citations.**

## Architecture

```
                ┌─────────────────┐
   PDF file --> │  pdf_processor   │  extracts text page-by-page,
                │                  │  splits into overlapping chunks
                └────────┬─────────┘
                         │ TextChunk objects
                         ▼
                ┌──────────────────┐
                │ embedding_service │  sentence-transformers
                │  (all-MiniLM-L6)  │  text -> 384-dim vector
                └────────┬──────────┘
                         │ vectors
                         ▼
                ┌──────────────────┐
                │   vector_store    │  Qdrant - stores vector +
                │     (Qdrant)      │  metadata (text, page, source)
                └────────┬──────────┘
                         │
   Question -->  embed --┤
                         ▼
                  search top_k similar chunks
                         │
                         ▼
                ┌──────────────────┐
                │   llm_service     │  Groq (Llama 3.3) generates
                │                   │  answer grounded in retrieved
                │                   │  chunks, with citations
                └──────────────────┘
                         │
                         ▼
                  Answer + Sources
```

## Setup

### 1. Start Qdrant (vector database)

```bash
docker compose up -d
```

This starts Qdrant on `localhost:6333`. Dashboard: http://localhost:6333/dashboard

### 2. Install Python dependencies

```bash
cd backend
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and add your free Groq API key from https://console.groq.com

### 4. Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

Visit http://localhost:8000/docs for interactive API documentation.

## Using the API

### Upload a PDF

```bash
curl -X POST "http://localhost:8000/api/ingest/pdf" \
  -F "file=@/path/to/document.pdf"
```

Response:
```json
{
  "filename": "document.pdf",
  "pages_processed": 12,
  "chunks_created": 34,
  "message": "Successfully ingested 'document.pdf'"
}
```

### Ask a question

```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "How does the system detect the CRS of a LAS file?"}'
```

Response:
```json
{
  "question": "How does the system detect the CRS of a LAS file?",
  "answer": "The system parses the LAS file header along with Variable Length Records (VLRs) and Extended VLRs (Source: document.pdf, page 2)...",
  "sources": [
    {
      "text": "To detect the CRS of a LAS file without loading...",
      "source_document": "document.pdf",
      "page_number": 2,
      "score": 0.81
    }
  ]
}
```

### Check status

```bash
curl http://localhost:8000/api/health
```

## File structure

```
backend/
├── app/
│   ├── config.py              # settings loaded from .env
│   ├── schemas.py              # request/response models
│   ├── main.py                 # FastAPI app + router wiring
│   ├── services/
│   │   ├── pdf_processor.py    # PDF -> chunks
│   │   ├── embedding_service.py # text -> vectors
│   │   ├── vector_store.py     # Qdrant operations
│   │   └── llm_service.py      # Groq answer generation
│   └── routers/
│       ├── ingest.py           # POST /api/ingest/pdf
│       ├── query.py            # POST /api/query
│       └── health.py           # GET /api/health, admin
├── requirements.txt
└── .env.example
```

## What's tested

- `pdf_processor.chunk_page_text`: verified to correctly split text on
  paragraph boundaries, hard-split oversized paragraphs, and carry
  forward overlap between chunks (see inline example below).
- Full pipeline (`process_pdf`) verified against a 2-page sample PDF —
  correctly tracks page numbers and produces 4 chunks with overlapping
  content at the page-1/page-2 boundary chunks.
- FastAPI app verified to wire all routes correctly: `/api/health`,
  `/api/ingest/pdf`, `/api/query`, `/api/admin/clear`.

To reproduce the chunking test yourself:
```python
from app.services.pdf_processor import chunk_page_text, count_tokens

text = "Your long paragraph text here..."
chunks = chunk_page_text(text, chunk_size=50, chunk_overlap=10)
for c in chunks:
    print(count_tokens(c), c)
```
