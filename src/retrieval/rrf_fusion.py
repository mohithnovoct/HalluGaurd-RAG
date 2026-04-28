"""
M2 — Reciprocal Rank Fusion (RRF)
===================================
Combines results from dense and sparse (BM25) retrievers using
Reciprocal Rank Fusion with configurable constant k.
"""

from __future__ import annotations

from typing import Optional
from collections import defaultdict

from loguru import logger

from src.config import settings
from src.retrieval.dense_retriever import RetrievedPassage


def reciprocal_rank_fusion(
    *ranked_lists: list[RetrievedPassage],
    k: Optional[int] = None,
    top_n: Optional[int] = None,
) -> list[RetrievedPassage]:
    """
    Combine multiple ranked passage lists using Reciprocal Rank Fusion.

    RRF score for a document d across m rankers:
        RRF(d) = Σ  1 / (k + rank_i(d))

    Parameters
    ----------
    *ranked_lists : list[RetrievedPassage]
        One or more ranked lists to fuse.
    k : int, optional
        Fusion constant (default 60). Higher values reduce the impact
        of high-ranking items. Standard value from the RRF paper.
    top_n : int, optional
        Number of results to return. Defaults to retrieval top_k.

    Returns
    -------
    list[RetrievedPassage]
        Fused and re-sorted passage list.
    """
    k = k or settings.retrieval.rrf_k
    top_n = top_n or settings.retrieval.top_k

    # Track scores and passage objects by text fingerprint
    scores: dict[str, float] = defaultdict(float)
    passage_map: dict[str, RetrievedPassage] = {}

    for ranked_list in ranked_lists:
        for rank, passage in enumerate(ranked_list, start=1):
            # Use text hash as deduplication key
            key = passage.text[:200]  # first 200 chars as fingerprint
            scores[key] += 1.0 / (k + rank)
            if key not in passage_map:
                passage_map[key] = passage

    # Sort by fused score
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    fused = []
    for key in sorted_keys[:top_n]:
        passage = passage_map[key]
        passage.score = scores[key]
        passage.metadata["rrf_score"] = scores[key]
        fused.append(passage)

    logger.debug(
        "RRF fused {} lists → {} results (k={})",
        len(ranked_lists), len(fused), k,
    )
    return fused
