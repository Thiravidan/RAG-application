"""Self-Healing RAG Service.

Healing loop:
  1. Retrieve top-K chunks for original query.
  2. Check best similarity score against LOW_SCORE_THRESHOLD.
  3. If score too low → use QueryRewriter to rephrase and retry (up to MAX_RETRIES).
  4. Once best context is gathered → call LLM.
  5. Validate answer with AnswerValidator.
  6. Return answer + confidence + healing metadata.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator

from backend.core.answer_validator import AnswerValidator
from backend.core.config import get_settings
from backend.core.database import Database
from backend.core.llm import BaseLLM, get_llm
from backend.core.logger import get_logger
from backend.core.query_rewriter import QueryRewriter
from backend.core.retriever import Retriever, RetrievedChunk
from backend.models.schemas import SourceCitation
from backend.services.rag_service import _format_context, _to_citations

log = get_logger(__name__)

# Thresholds
LOW_SCORE_THRESHOLD = 0.35   # below this → trigger rewrite
MAX_RETRIES = 3              # max query rewrites before giving up


@dataclass
class HealingResult:
    answer: str
    sources: list[SourceCitation]
    conversation_id: str
    confidence: str                      # HIGH / MEDIUM / LOW / FAILED
    grounded: bool
    healing_triggered: bool
    rewrites_tried: list[str] = field(default_factory=list)
    best_score: float = 0.0
    issues: list[str] = field(default_factory=list)
    attempts: int = 1


SYSTEM_PROMPT = """You are a precise, helpful assistant answering questions using ONLY the provided context.

Rules:
- If the context does not contain the answer, say exactly: "I don't know based on the provided context."
- Cite sources inline using [n] markers.
- Be concise and structured.
"""


class SelfHealingRAGService:
    """RAG pipeline with automatic query rewriting and answer validation."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: BaseLLM | None = None,
        db: Database | None = None,
        rewriter: QueryRewriter | None = None,
        validator: AnswerValidator | None = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        self.db = db or Database()
        self.rewriter = rewriter or QueryRewriter(self.llm)
        self.validator = validator or AnswerValidator()
        self.default_k = get_settings().top_k

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        temperature: float = 0.2,
        conversation_id: str | None = None,
    ) -> HealingResult:
        k = top_k or self.default_k
        chunks, best_score, rewrites, attempts = self._heal_retrieve(question, k)
        messages = self._build_messages(question, chunks, conversation_id)
        answer_text = self.llm.chat(messages, temperature=temperature)
        sources = _to_citations(chunks)
        validation = self.validator.validate(
            answer_text,
            [c.text for c in chunks],
            best_retrieval_score=best_score,
        )
        cid = self._persist(conversation_id, question, answer_text, sources)
        return HealingResult(
            answer=answer_text,
            sources=sources,
            conversation_id=cid,
            confidence=validation["confidence"],
            grounded=validation["grounded"],
            healing_triggered=len(rewrites) > 0,
            rewrites_tried=rewrites,
            best_score=round(best_score, 4),
            issues=validation["issues"],
            attempts=attempts,
        )

    def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        temperature: float = 0.2,
        conversation_id: str | None = None,
    ) -> Iterator[str]:
        k = top_k or self.default_k
        chunks, best_score, rewrites, attempts = self._heal_retrieve(question, k)
        messages = self._build_messages(question, chunks, conversation_id)
        full: list[str] = []
        for delta in self.llm.stream(messages, temperature=temperature):
            full.append(delta)
            yield delta

        answer_text = "".join(full)
        sources = _to_citations(chunks)
        validation = self.validator.validate(
            answer_text, [c.text for c in chunks],
            best_retrieval_score=best_score,
        )
        cid = self._persist(conversation_id, question, answer_text, sources)
        tail = {
            "__final__": True,
            "conversation_id": cid,
            "sources": [s.model_dump() for s in sources],
            "confidence": validation["confidence"],
            "grounded": validation["grounded"],
            "healing_triggered": len(rewrites) > 0,
            "rewrites_tried": rewrites,
            "best_score": round(best_score, 4),
            "attempts": attempts,
            "issues": validation["issues"],
        }
        yield "\n" + json.dumps(tail)

    # ------------------------------------------------------------------ #
    # Healing loop                                                         #
    # ------------------------------------------------------------------ #

    def _heal_retrieve(
        self, question: str, k: int
    ) -> tuple[list[RetrievedChunk], float, list[str], int]:
        """Retrieve with automatic query rewriting if scores are too low."""
        rewrites_tried: list[str] = []
        attempts = 0

        chunks = self.retriever.retrieve(question, k)
        attempts += 1
        best_score = _best_score(chunks)

        if best_score >= LOW_SCORE_THRESHOLD:
            return chunks, best_score, rewrites_tried, attempts

        # --- Healing triggered ---
        log.warning(
            "Low retrieval score %.2f for query '%s' — triggering self-healing",
            best_score, question,
        )
        rewrites = self.rewriter.rewrite(question, best_score)

        for rewrite in rewrites[:MAX_RETRIES]:
            rewrites_tried.append(rewrite)
            new_chunks = self.retriever.retrieve(rewrite, k)
            attempts += 1
            new_score = _best_score(new_chunks)
            log.info("Rewrite '%s' → score %.2f", rewrite, new_score)
            if new_score > best_score:
                chunks = new_chunks
                best_score = new_score
            if best_score >= LOW_SCORE_THRESHOLD:
                log.info("Healing succeeded after %d rewrite(s)", len(rewrites_tried))
                break
        else:
            log.warning("Self-healing exhausted %d retries, best score: %.2f", MAX_RETRIES, best_score)

        return chunks, best_score, rewrites_tried, attempts

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _build_messages(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        conversation_id: str | None,
    ) -> list[dict]:
        context_block = _format_context(chunks)
        history = self._history_messages(conversation_id)
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above. Cite sources as [n]."
        )
        return [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                {"role": "user", "content": user_prompt}]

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


def _best_score(chunks: list[RetrievedChunk]) -> float:
    if not chunks:
        return 0.0
    # distance → similarity: similarity = 1 - distance (cosine)
    scores = [1.0 - (c.distance or 1.0) for c in chunks]
    return max(scores)
