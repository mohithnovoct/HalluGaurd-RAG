"""
M2 — Dense Retriever
=====================
Performs Approximate Nearest Neighbor (ANN) search against the
Qdrant vector store using dense embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from loguru import logger

from src.config import settings
from src.ingestion.embedder import Embedder
from src.ingestion.qdrant_uploader import QdrantUploader


@dataclass
class RetrievedPassage:
    """A retrieved passage with score and metadata."""
    text: str
    score: float
    source: str
    domain: str = "general"
    passage_id: str = ""
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class DenseRetriever:
    """
    Dense retrieval via Qdrant ANN search.

    Parameters
    ----------
    embedder : Embedder, optional
        Pre-initialized embedder. Created if not provided.
    qdrant : QdrantUploader, optional
        Pre-initialized Qdrant client wrapper. Created if not provided.
    top_k : int, optional
        Number of results to retrieve.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        qdrant: Optional[QdrantUploader] = None,
        top_k: Optional[int] = None,
    ):
        self.embedder = embedder or Embedder()
        self.qdrant = qdrant or QdrantUploader()
        self.top_k = top_k or settings.retrieval.top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        domain_filter: Optional[str] = None,
    ) -> list[RetrievedPassage]:
        """
        Retrieve passages similar to the query.

        Parameters
        ----------
        query : str
            User question.
        top_k : int, optional
            Override default top_k.
        domain_filter : str, optional
            Filter results by domain tag.

        Returns
        -------
        list[RetrievedPassage]
            Ranked list of retrieved passages.
        """
        k = top_k or self.top_k
        query_embedding = self.embedder.embed_query(query)

        # Build optional filter
        query_filter = None
        if domain_filter:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="domain",
                        match=MatchValue(value=domain_filter),
                    )
                ]
            )

        response = self.qdrant.client.query_points(
            collection_name=self.qdrant.collection_name,
            query=query_embedding.tolist(),
            limit=k,
            query_filter=query_filter,
        )

        passages = []
        for hit in response.points:
            payload = hit.payload or {}
            passages.append(RetrievedPassage(
                text=payload.get("text", ""),
                score=hit.score,
                source=payload.get("source", ""),
                domain=payload.get("domain", "general"),
                passage_id=str(hit.id),
                metadata=payload,
            ))

        logger.debug("Dense retrieval: {} results for query '{}'", len(passages), query[:80])
        return passages
