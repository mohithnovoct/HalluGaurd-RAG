"""
M3 — Provenance Tracker
=========================
Aggregates token-level provenance information from CDSA to produce
passage-level attribution and Source Grounding Score (SGS).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class ProvenanceReport:
    """Aggregated provenance report for a generated answer."""
    total_tokens: int = 0
    grounded_tokens: int = 0
    parametric_tokens: int = 0
    source_grounding_score: float = 0.0
    passage_attribution: dict[str, int] = field(default_factory=dict)
    token_details: list[dict] = field(default_factory=list)


class ProvenanceTracker:
    """
    Tracks which passages each generated token originates from and
    computes the Source Grounding Score (SGS).

    SGS = # grounded content tokens / # total content tokens

    Functional words (articles, prepositions) are excluded from
    the grounding score as they are expected to be parametric.
    """

    # Common functional words to exclude from grounding score
    FUNCTIONAL_WORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "shall", "can",
        "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "and", "but", "or", "nor", "not", "so",
        "yet", "both", "either", "neither", "each", "every", "all",
        "this", "that", "these", "those", "it", "its", "they", "them",
        "their", "he", "she", "his", "her", "we", "our", "you", "your",
    }

    def __init__(self):
        self._provenance_log: list[dict] = []

    def build_report(
        self,
        provenance_log: list[dict],
        exclude_functional: bool = True,
    ) -> ProvenanceReport:
        """
        Build an aggregated provenance report.

        Parameters
        ----------
        provenance_log : list[dict]
            Token-level provenance from CDSA processor.
            Each entry: {token_id, token_text, grounded, passage_id}
        exclude_functional : bool
            If True, exclude functional words from SGS calculation.

        Returns
        -------
        ProvenanceReport
            Aggregated provenance statistics.
        """
        self._provenance_log = provenance_log

        # Filter content tokens if requested
        if exclude_functional:
            content_tokens = [
                e for e in provenance_log
                if e.get("token_text", "").strip().lower()
                not in self.FUNCTIONAL_WORDS
            ]
        else:
            content_tokens = provenance_log

        total = len(content_tokens)
        grounded = sum(1 for e in content_tokens if e.get("grounded", False))
        parametric = total - grounded

        # Count tokens per passage
        passage_counter = Counter(
            e["passage_id"]
            for e in content_tokens
            if e.get("grounded", False)
        )

        report = ProvenanceReport(
            total_tokens=total,
            grounded_tokens=grounded,
            parametric_tokens=parametric,
            source_grounding_score=grounded / total if total > 0 else 0.0,
            passage_attribution=dict(passage_counter),
            token_details=provenance_log,
        )

        logger.debug(
            "Provenance: {}/{} tokens grounded (SGS={:.2%})",
            grounded, total, report.source_grounding_score,
        )
        return report
