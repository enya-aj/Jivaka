import logging
from abc import ABC, abstractmethod
from typing import Optional

from jivaka.ingestion.extraction.llm_client import OllamaClient

logger = logging.getLogger(__name__)

MAX_SUMMARY_CHARS = 700
MAX_EXCERPT_CHARS = 3500

_PROMPT_TEMPLATE = """You are summarizing a medical document for a clinician browsing a \
document library. Using ONLY the excerpt and key terms below, write a short plain-language \
summary of 2-3 sentences: what the document is and what it covers. Do not invent details \
that are not supported by the text.

Respond with strict JSON only, in this shape and no other text:
{{"summary": "..."}}

Document name: {name}
Key terms found: {terms}

Excerpt from the start of the document:
\"\"\"
{excerpt}
\"\"\"
"""


class DocumentSummarizer(ABC):
    @abstractmethod
    def summarize(self, name: str, excerpt: str, key_terms: list[str]) -> Optional[str]:
        """Returns a short summary, or None if one couldn't be produced."""


class LLMDocumentSummarizer(DocumentSummarizer):
    def __init__(self, client: Optional[OllamaClient] = None):
        self.client = client or OllamaClient()

    def summarize(self, name: str, excerpt: str, key_terms: list[str]) -> Optional[str]:
        if not excerpt.strip():
            return None
        prompt = _PROMPT_TEMPLATE.format(
            name=name,
            terms=", ".join(key_terms) if key_terms else "(none extracted)",
            excerpt=excerpt[:MAX_EXCERPT_CHARS],
        )
        try:
            raw = self.client.generate_json(prompt)
        except Exception:
            # Summaries are a nicety - a failed one must never fail the ingest.
            logger.exception("Summary generation failed for %s", name)
            return None
        summary = str(raw.get("summary", "")).strip() if isinstance(raw, dict) else ""
        return summary[:MAX_SUMMARY_CHARS] or None
