"""
llm_service.py
---------------
Wraps calls to the Groq API for generating final answers.

WHY GROQ?
- Free tier with generous limits
- Extremely fast inference (LPU hardware)
- Hosts open models like Llama 3.3 - good talking point: "I used an
  open-weight model via Groq's inference API rather than OpenAI"

PROMPT DESIGN:
The core RAG prompt pattern is:
  1. System instruction: "Answer ONLY using the provided context.
     If the answer isn't in the context, say you don't know."
  2. Inject retrieved chunks as "context"
  3. Ask the user's actual question

This is called "grounding" - it reduces hallucination by forcing the
model to rely on retrieved text rather than its own (possibly wrong
or outdated) parametric knowledge. We'll measure how well this works
in the evaluation phase (faithfulness metric).
"""

from groq import Groq
from typing import List, Dict, Any
from app.config import settings


SYSTEM_PROMPT = """You are a helpful assistant that answers questions \
based ONLY on the provided context excerpts from documents.

Rules:
- Only use information found in the context below to answer.
- If the context does not contain enough information to answer the \
question, say "I don't have enough information in the provided documents \
to answer that" - do not make up an answer.
- When you use information from a specific excerpt, mention which \
source document and page number it came from.
- Be concise and direct.
"""


class LLMService:
    def __init__(self, api_key: str, model: str):
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Generate an answer to `question` grounded in `context_chunks`.

        context_chunks: list of dicts from VectorStore.search(), each
        containing 'text', 'source_document', 'page_number', 'score'.
        """
        context_text = self._format_context(context_chunks)

        user_message = f"""Context excerpts:
{context_text}

Question: {question}

Answer the question using only the context above."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,  # low temperature = more deterministic, factual answers
            max_tokens=1024,
        )

        return response.choices[0].message.content

    @staticmethod
    def _format_context(context_chunks: List[Dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a numbered list the LLM can
        reference, including source metadata for citation.
        """
        formatted = []
        for i, chunk in enumerate(context_chunks, start=1):
            formatted.append(
                f"[Excerpt {i} - Source: {chunk['source_document']}, "
                f"Page {chunk['page_number']}]\n{chunk['text']}"
            )
        return "\n\n".join(formatted)


# Singleton instance
llm_service = LLMService(api_key=settings.groq_api_key, model=settings.groq_model)
