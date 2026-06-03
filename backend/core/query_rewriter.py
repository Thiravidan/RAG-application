"""Query rewriter — uses LLM to rephrase a query when retrieval confidence is low."""
from __future__ import annotations

from backend.core.llm import BaseLLM, get_llm
from backend.core.logger import get_logger

log = get_logger(__name__)

REWRITE_PROMPT = """You are a search query optimizer for a document retrieval system.

The user asked: "{query}"
The retrieval system returned chunks with low similarity scores (best score: {best_score:.2f}).
This means the original query didn't match well with the document content.

Rewrite the query in 2-3 different ways to improve retrieval. Each rewrite should:
- Use different vocabulary / synonyms
- Be more specific or more general
- Focus on key concepts rather than phrasing

Return ONLY a Python list of 3 strings, nothing else. Example:
["rewrite one", "rewrite two", "rewrite three"]
"""


class QueryRewriter:
    """Uses the LLM to generate alternative phrasings of a query."""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self._llm = llm or get_llm()

    def rewrite(self, query: str, best_score: float) -> list[str]:
        """Returns up to 3 alternative query strings."""
        prompt = REWRITE_PROMPT.format(query=query, best_score=best_score)
        try:
            raw = self._llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.4,
            )
            # Safely eval the returned list
            import ast
            rewrites = ast.literal_eval(raw.strip())
            if isinstance(rewrites, list):
                result = [str(r) for r in rewrites[:3]]
                log.info("Query rewritten into %d variants: %s", len(result), result)
                return result
        except Exception as e:  # noqa: BLE001
            log.warning("Query rewrite failed: %s", e)
        # Fallback: simple keyword extraction
        keywords = " ".join(
            w for w in query.split() if len(w) > 4
        )
        return [keywords, f"explain {query}", f"details about {query}"]
