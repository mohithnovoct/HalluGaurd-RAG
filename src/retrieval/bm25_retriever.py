"""
M2 — BM25 Retriever
====================
Sparse lexical retrieval using BM25 (Okapi BM25).
Operates over an in-memory index of text chunks.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from src.retrieval.dense_retriever import RetrievedPassage
from src.config import settings


class BM25Retriever:
    """
    BM25-based sparse retriever.

    Builds an in-memory BM25 index over a corpus of text passages.
    Useful as a complement to dense retrieval — captures exact
    lexical matches that embedding models may miss.

    Parameters
    ----------
    top_k : int, optional
        Number of results to return. Defaults to config value.
    """

    def __init__(self, top_k: Optional[int] = None):
        self.top_k = top_k or settings.retrieval.top_k
        self._corpus: list[dict] = []
        self._tokenised: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """Simple whitespace + lowercase tokenisation."""
        return text.lower().split()

    def index(self, passages: list[dict]):
        """
        Build the BM25 index.

        Parameters
        ----------
        passages : list[dict]
            Each dict must contain at least ``text``. Optional keys:
            ``source``, ``domain``, ``passage_id``.
        """
        self._corpus = passages
        self._tokenised = [self._tokenise(p["text"]) for p in passages]
        self._bm25 = BM25Okapi(self._tokenised)
        logger.info("BM25 index built with {} documents", len(passages))

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievedPassage]:
        """
        Retrieve passages matching the query.

        Parameters
        ----------
        query : str
            User question.
        top_k : int, optional
            Override default top_k.

        Returns
        -------
        list[RetrievedPassage]
            Ranked passages by BM25 score.
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built — call .index() first")

        k = top_k or self.top_k
        query_tokens = self._tokenise(query)
        scores = self._bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:k]

        passages = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            doc = self._corpus[idx]
            passages.append(RetrievedPassage(
                text=doc.get("text", ""),
                score=float(scores[idx]),
                source=doc.get("source", ""),
                domain=doc.get("domain", "general"),
                passage_id=doc.get("passage_id", str(idx)),
                metadata=doc,
            ))

        logger.debug("BM25 retrieval: {} results for query '{}'", len(passages), query[:80])
        return passages
