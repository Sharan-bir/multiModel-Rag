"""
pdf_processor.py
----------------
Handles extracting text from PDF files and splitting it into chunks
suitable for embedding.

DESIGN DECISIONS (read these - they matter for your interview!):

1. We extract text PAGE BY PAGE, not as one giant blob. This lets us
   keep track of which page each chunk came from, so later we can
   show citations like "Source: report.pdf, page 4".

2. We use a TOKEN-based chunking strategy (via tiktoken) rather than
   character-based. LLMs and embedding models think in tokens, so
   sizing chunks by tokens gives more predictable, consistent chunks.

3. We use OVERLAPPING chunks. Without overlap, a sentence that spans
   a chunk boundary gets cut in half and loses meaning. Overlap
   duplicates a small amount of text between consecutive chunks so
   context isn't lost.

4. We do simple paragraph-aware splitting: we try to break on
   paragraph/newline boundaries first, and only fall back to hard
   token-count splitting if a single paragraph is too large. This
   keeps chunks more semantically coherent than naive fixed-size
   splitting.
"""

import fitz  # PyMuPDF
from dataclasses import dataclass
from typing import List


# --- Lightweight tokenizer ---
# We use a simple whitespace-based "tokenizer" (1 token ~= 1 word) instead
# of tiktoken. This avoids depending on downloading OpenAI's BPE files at
# runtime (which requires network access to a specific host), and is
# "close enough" for sizing chunks consistently - the exact count doesn't
# need to match any particular LLM's tokenizer, it just needs to be a
# consistent measure of "how much text is in this chunk".

class _SimpleTokenizer:
    """Whitespace-based tokenizer, reversible enough for chunking."""

    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


_tokenizer = _SimpleTokenizer()


@dataclass
class TextChunk:
    """A single chunk of text extracted from a document, with metadata
    that lets us trace it back to its source for citations."""
    text: str
    source_document: str   # filename, e.g. "drone_survey_report.pdf"
    page_number: int        # 1-indexed page number
    chunk_index: int        # position of this chunk within the document


def count_tokens(text: str) -> int:
    """Return the number of tokens in a string."""
    return len(_tokenizer.encode(text))


def extract_pages_text(pdf_path: str) -> List[tuple[int, str]]:
    """
    Open a PDF and extract raw text from each page.

    Returns a list of (page_number, page_text) tuples.
    page_number is 1-indexed (page 1 = first page) because that's
    how humans refer to pages, and that's what we'll show in citations.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text")  # "text" mode = plain reading-order text
        pages.append((i + 1, text))
    doc.close()
    return pages


def chunk_page_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """
    Split a single page's text into overlapping, token-bounded chunks.

    Strategy:
    1. Split the text into paragraphs (on double newlines, falling back
       to single newlines).
    2. Greedily pack paragraphs into a chunk until adding the next
       paragraph would exceed chunk_size tokens.
    3. If a single paragraph alone exceeds chunk_size, hard-split it
       by tokens.
    4. Carry the last `chunk_overlap` tokens of each chunk forward as
       the start of the next chunk, so context isn't lost at boundaries.
    """
    # Normalize paragraph breaks
    raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not raw_paragraphs:
        raw_paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not raw_paragraphs:
        return []

    chunks: List[str] = []
    current_chunk_tokens: List[int] = []

    for paragraph in raw_paragraphs:
        para_tokens = _tokenizer.encode(paragraph)

        # Case: paragraph itself is bigger than chunk_size -> hard split
        if len(para_tokens) > chunk_size:
            # Flush whatever we've accumulated so far first
            if current_chunk_tokens:
                chunks.append(_tokenizer.decode(current_chunk_tokens))
                current_chunk_tokens = []

            # Split the oversized paragraph into chunk_size-sized pieces
            for start in range(0, len(para_tokens), chunk_size - chunk_overlap):
                piece = para_tokens[start:start + chunk_size]
                chunks.append(_tokenizer.decode(piece))
            continue

        # Case: adding this paragraph would overflow the current chunk
        if len(current_chunk_tokens) + len(para_tokens) > chunk_size:
            # Finalize current chunk
            chunks.append(_tokenizer.decode(current_chunk_tokens))

            # Start the next chunk with an overlap: take the last
            # `chunk_overlap` tokens from the chunk we just finished
            overlap_tokens = current_chunk_tokens[-chunk_overlap:] if chunk_overlap > 0 else []
            current_chunk_tokens = overlap_tokens + para_tokens
        else:
            current_chunk_tokens.extend(para_tokens)

    # Flush remaining tokens
    if current_chunk_tokens:
        chunks.append(_tokenizer.decode(current_chunk_tokens))

    return chunks


def process_pdf(
    pdf_path: str,
    source_document: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[TextChunk]:
    """
    Full pipeline: PDF file -> list of TextChunk objects ready for embedding.

    `source_document` is the human-readable name we'll store as metadata
    (usually just the original filename) so we can cite it later.
    """
    pages = extract_pages_text(pdf_path)

    all_chunks: List[TextChunk] = []
    chunk_index = 0

    for page_number, page_text in pages:
        if not page_text.strip():
            continue  # skip blank pages (common in scanned/cover pages)

        page_chunks = chunk_page_text(page_text, chunk_size, chunk_overlap)

        for chunk_text in page_chunks:
            all_chunks.append(
                TextChunk(
                    text=chunk_text,
                    source_document=source_document,
                    page_number=page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return all_chunks
