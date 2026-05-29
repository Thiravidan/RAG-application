"""RAG orchestration: retrieve context, build prompt, call LLM."""
from __future__ import annotations

import json
from typing import Iterator

from backend.core.config import get_settings
from backend.core.database import Database
from backend.core.llm import BaseLLM, get_llm
from backend.core.logger import get_logger
from backend.core.retriever import Retriever, RetrievedChunk
from backend.models.schemas import SourceCitation

log = get_logger(__name__)


SYSTEM_PROMPT = """You are a precise, helpful assistant answering questions using ONLY the provided context.

Rules:
- If the context does not contain the answer, say you don't know. Do not invent facts.
- Cite sources inline using [n] markers that map to the numbered context blocks.
- Be concise and structured. Use bullet points when listing.
"""


class RAGService:
    """High-level RAG pipeline."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: BaseLLM | None = None,
        db: Database | None = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        self.db = db or Database()
        self.default_k = get_settings().top_k

    # ---------- public API ----------
    def answer(
        self,
        question: str,
        top_k: int | None = None,
        temperature: float = 0.2,
        conversation_id: str | None = None,
    ) -> tuple[str, list[SourceCitation], str]:
        chunks, messages = self._prepare(question, top_k, conversation_id)
        answer_text = self.llm.chat(messages, temperature=temperature)
        sources = _to_citations(chunks)
        cid = self._persist(conversation_id, question, answer_text, sources)
        return answer_text, sources, cid

    def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        temperature: float = 0.2,
        conversation_id: str | None = None,
    ) -> Iterator[str]:
        """Yields token deltas, then a final JSON line with sources + conversation_id."""
        chunks, messages = self._prepare(question, top_k, conversation_id)
        full: list[str] = []
        for delta in self.llm.stream(messages, temperature=temperature):
            full.append(delta)
            yield delta
        answer_text = "".join(full)
        sources = _to_citations(chunks)
        cid = self._persist(conversation_id, question, answer_text, sources)
        tail = {
            "__final__": True,
            "conversation_id": cid,
            "sources": [s.model_dump() for s in sources],
        }
        yield "\n" + json.dumps(tail)

    # ---------- internals ----------
    def _prepare(
        self,
        question: str,
        top_k: int | None,
        conversation_id: str | None,
    ) -> tuple[list[RetrievedChunk], list[dict]]:
        chunks = self.retriever.retrieve(question, top_k or self.default_k)
        context_block = _format_context(chunks)
        history = self._history_messages(conversation_id)
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above. Cite sources as [n]."
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                    {"role": "user", "content": user_prompt}]
        return chunks, messages

    def _history_messages(self, conversation_id: str | None) -> list[dict]:
        if not conversation_id:
            return []
        rows = self.db.get_history(conversation_id, limit=10)
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def _persist(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
        sources: list[SourceCitation],
    ) -> str:
        cid = conversation_id or self.db.create_conversation()
        self.db.add_message(cid, "user", question)
        self.db.add_message(
            cid, "assistant", answer,
            sources_json=json.dumps([s.model_dump() for s in sources]),
        )
        return cid


# ====================================================================
# Helpers
# ====================================================================
def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(no context available)"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] Source: {c.source} (chunk {c.chunk_index})\n{c.text}")
    return "\n\n".join(blocks)


def _to_citations(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
    out = []
    for c in chunks:
        snippet = c.text.strip().replace("\n", " ")
        if len(snippet) > 240:
            snippet = snippet[:240] + "..."
        out.append(
            SourceCitation(
                source=c.source,
                chunk_index=c.chunk_index,
                distance=c.distance,
                snippet=snippet,
            )
        )
    return out
