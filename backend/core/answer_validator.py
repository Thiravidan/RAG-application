"""Answer validator — checks whether the LLM answer is grounded in context."""
from __future__ import annotations

from backend.core.logger import get_logger

log = get_logger(__name__)

# If the answer contains these phrases, the LLM admitted it doesn't know
DONT_KNOW_MARKERS = [
    "i don't know",
    "i do not know",
    "not mentioned",
    "not provided",
    "no information",
    "cannot find",
    "not in the context",
    "context does not",
    "not available in",
    "unable to find",
    "no relevant",
]


class AnswerValidator:
    """Validates that an answer is grounded and not a hallucination or empty refusal."""

    def validate(
        self,
        answer: str,
        context_chunks: list[str],
        min_context_score: float = 0.30,
        best_retrieval_score: float = 1.0,
    ) -> dict:
        """
        Returns a dict:
          grounded       bool  — answer uses context (not hallucinated)
          confidence     str   — HIGH / MEDIUM / LOW / FAILED
          issues         list  — human-readable problems found
        """
        issues: list[str] = []
        answer_lower = answer.lower().strip()

        # --- Check 1: Empty answer ---
        if not answer_lower or len(answer_lower) < 10:
            issues.append("Answer is empty or too short.")

        # --- Check 2: LLM admitted it doesn't know ---
        dont_know = any(m in answer_lower for m in DONT_KNOW_MARKERS)
        if dont_know:
            issues.append("LLM indicated the answer is not in the context.")

        # --- Check 3: Retrieval score too low ---
        if best_retrieval_score < min_context_score:
            issues.append(
                f"Best retrieval similarity {best_retrieval_score:.2f} is below "
                f"threshold {min_context_score:.2f} — context may be irrelevant."
            )

        # --- Check 4: No context was retrieved ---
        if not context_chunks:
            issues.append("No context chunks were retrieved.")

        # --- Assign confidence ---
        if issues:
            if dont_know or not context_chunks:
                confidence = "FAILED"
                grounded = False
            elif best_retrieval_score < min_context_score:
                confidence = "LOW"
                grounded = False
            else:
                confidence = "LOW"
                grounded = True
        elif best_retrieval_score >= 0.60:
            confidence = "HIGH"
            grounded = True
        elif best_retrieval_score >= 0.40:
            confidence = "MEDIUM"
            grounded = True
        else:
            confidence = "LOW"
            grounded = True

        log.info(
            "Answer validation: confidence=%s grounded=%s score=%.2f issues=%s",
            confidence, grounded, best_retrieval_score, issues,
        )
        return {"grounded": grounded, "confidence": confidence, "issues": issues}
