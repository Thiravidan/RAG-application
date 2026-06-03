"""Tests for self-healing RAG components."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from backend.core.answer_validator import AnswerValidator
from backend.core.query_rewriter import QueryRewriter
from backend.core.retriever import RetrievedChunk
from backend.services.self_healing_rag import (
    SelfHealingRAGService,
    _best_score,
    LOW_SCORE_THRESHOLD,
)


# ===========================================================================
# Helpers
# ===========================================================================
def _chunk(dist: float = 0.3, text: str = "some useful context") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source="doc.txt",
        chunk_index=0,
        distance=dist,
        metadata={},
    )


class FakeLLM:
    def __init__(self, response: str = "The answer is 42."):
        self.response = response
        self.calls: list[list] = []

    def chat(self, messages, temperature=0.2, **_):
        self.calls.append(messages)
        return self.response

    def stream(self, messages, temperature=0.2, **_):
        yield self.response


# ===========================================================================
# _best_score
# ===========================================================================
class TestBestScore:
    def test_empty(self):
        assert _best_score([]) == 0.0

    def test_single(self):
        # distance=0.4 → similarity=0.6
        assert abs(_best_score([_chunk(0.4)]) - 0.6) < 1e-6

    def test_best_taken(self):
        chunks = [_chunk(0.8), _chunk(0.2)]
        # best similarity = 1-0.2 = 0.8
        assert abs(_best_score(chunks) - 0.8) < 1e-6


# ===========================================================================
# AnswerValidator
# ===========================================================================
class TestAnswerValidator:
    def setup_method(self):
        self.v = AnswerValidator()

    def test_high_confidence(self):
        result = self.v.validate(
            "Machine learning uses training data to learn patterns.",
            context_chunks=["Machine learning uses training data to learn patterns."],
            best_retrieval_score=0.75,
        )
        assert result["confidence"] == "HIGH"
        assert result["grounded"] is True
        assert result["issues"] == []

    def test_failed_on_dont_know(self):
        result = self.v.validate(
            "I don't know based on the provided context.",
            context_chunks=["some context"],
            best_retrieval_score=0.65,
        )
        assert result["confidence"] == "FAILED"
        assert result["grounded"] is False
        assert len(result["issues"]) > 0

    def test_low_score_triggers_low_confidence(self):
        result = self.v.validate(
            "Here is some answer text.",
            context_chunks=["here is some answer text"],
            best_retrieval_score=0.20,
        )
        assert result["confidence"] == "LOW"
        assert result["grounded"] is False

    def test_no_context_is_failed(self):
        result = self.v.validate(
            "Some answer.",
            context_chunks=[],
            best_retrieval_score=0.0,
        )
        assert result["confidence"] == "FAILED"
        assert result["grounded"] is False

    def test_medium_confidence(self):
        result = self.v.validate(
            "The product is called NovaDash and costs ₹7,999.",
            context_chunks=["The product is called NovaDash"],
            best_retrieval_score=0.50,
        )
        assert result["confidence"] == "MEDIUM"
        assert result["grounded"] is True


# ===========================================================================
# QueryRewriter
# ===========================================================================
class TestQueryRewriter:
    def test_returns_list_of_strings(self):
        fake_llm = FakeLLM(response='["rewrite one", "rewrite two", "rewrite three"]')
        rw = QueryRewriter(llm=fake_llm)
        rewrites = rw.rewrite("what is the price?", best_score=0.20)
        assert isinstance(rewrites, list)
        assert len(rewrites) == 3
        assert all(isinstance(r, str) for r in rewrites)

    def test_fallback_on_bad_llm_output(self):
        fake_llm = FakeLLM(response="not a python list at all")
        rw = QueryRewriter(llm=fake_llm)
        rewrites = rw.rewrite("what is the price?", best_score=0.20)
        assert isinstance(rewrites, list)
        assert len(rewrites) == 3


# ===========================================================================
# SelfHealingRAGService
# ===========================================================================
class TestSelfHealingRAGService:
    def _make_svc(
        self,
        retrieval_score_seq: list[float],
        llm_response: str = "The answer from context.",
    ) -> tuple[SelfHealingRAGService, MagicMock]:
        """
        retrieval_score_seq: each call to retriever.retrieve returns a chunk
        with the next distance in the list (distance = 1 - similarity).
        """
        mock_retriever = MagicMock()
        call_count = [0]

        def fake_retrieve(q, k):
            idx = min(call_count[0], len(retrieval_score_seq) - 1)
            dist = retrieval_score_seq[idx]
            call_count[0] += 1
            return [_chunk(dist)]

        mock_retriever.retrieve.side_effect = fake_retrieve

        fake_llm = FakeLLM(response=llm_response)

        # Rewriter returns 3 fixed rewrites
        mock_rewriter = MagicMock()
        mock_rewriter.rewrite.return_value = [
            "rewrite one", "rewrite two", "rewrite three"
        ]

        mock_db = MagicMock()
        mock_db.get_history.return_value = []
        mock_db.create_conversation.return_value = "conv-123"

        svc = SelfHealingRAGService(
            retriever=mock_retriever,
            llm=fake_llm,
            db=mock_db,
            rewriter=mock_rewriter,
        )
        return svc, mock_retriever

    def test_high_score_no_healing(self):
        """When retrieval score is already above threshold, no rewriting happens."""
        # distance=0.3 → similarity=0.7 > LOW_SCORE_THRESHOLD=0.35
        svc, mock_ret = self._make_svc([0.3])
        result = svc.answer("what is NovaDash?")
        assert result.healing_triggered is False
        assert result.rewrites_tried == []
        assert result.attempts == 1
        assert mock_ret.retrieve.call_count == 1

    def test_low_score_triggers_healing(self):
        """When first retrieval is low, rewriter is called and additional queries run."""
        # First call: low score (dist=0.9 → sim=0.1)
        # Second call: still low
        # Third call: still low
        svc, mock_ret = self._make_svc([0.9, 0.9, 0.9])
        result = svc.answer("vague question")
        assert result.healing_triggered is True
        assert len(result.rewrites_tried) > 0
        assert result.attempts > 1

    def test_healing_succeeds_on_second_try(self):
        """Second rewrite improves score above threshold."""
        # first: low (sim=0.1), second: high (sim=0.8)
        svc, mock_ret = self._make_svc([0.9, 0.2])
        result = svc.answer("what about pricing?")
        assert result.healing_triggered is True
        # best score should be ~0.8
        assert result.best_score >= LOW_SCORE_THRESHOLD

    def test_stream_yields_text_then_metadata(self):
        """Streaming path yields text tokens then a JSON envelope."""
        svc, _ = self._make_svc([0.3])
        chunks = list(svc.stream_answer("what is NovaDash?"))
        assert len(chunks) >= 2
        # last item should be a JSON line
        last = chunks[-1].strip()
        meta = json.loads(last)
        assert meta["__final__"] is True
        assert "confidence" in meta
        assert "sources" in meta

    def test_answer_includes_all_metadata_fields(self):
        svc, _ = self._make_svc([0.3])
        result = svc.answer("What is NovaDash?")
        assert hasattr(result, "answer")
        assert hasattr(result, "confidence")
        assert hasattr(result, "grounded")
        assert hasattr(result, "healing_triggered")
        assert hasattr(result, "rewrites_tried")
        assert hasattr(result, "best_score")
        assert hasattr(result, "attempts")
        assert hasattr(result, "issues")
