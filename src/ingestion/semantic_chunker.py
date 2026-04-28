"""
M1 — Semantic Chunker
=====================
Splits documents into semantically coherent chunks using sliding-window
cosine similarity between sentence embeddings. Targets 150–250 tokens
per chunk as specified in Section 2.2.1 of the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

from src.config import settings


@dataclass
class Chunk:
    """A semantically coherent text chunk with metadata."""
    text: str
    chunk_id: int
    source: str
    domain: str = "general"
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences using regex.
    Handles common abbreviations and decimal numbers.
    """
    # Split on sentence-ending punctuation followed by whitespace and uppercase
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    # Also split on double newlines (paragraph breaks)
    result = []
    for sent in sentences:
        parts = sent.split("\n\n")
        result.extend(p.strip() for p in parts if p.strip())
    return result


def _approximate_tokens(text: str) -> int:
    """Approximate token count using whitespace splitting."""
    return len(text.split())


class SemanticChunker:
    """
    Semantic chunker that groups sentences by topic coherence.

    Uses a sliding window approach: consecutive sentences whose embedding
    cosine similarity exceeds the threshold are grouped together, subject
    to min/max token constraints.

    Parameters
    ----------
    embedding_model : optional
        Pre-loaded SentenceTransformer model. If None, loaded on first use.
    similarity_threshold : float
        Cosine similarity threshold for grouping sentences (default 0.75).
    min_tokens : int
        Minimum tokens per chunk (default 150).
    max_tokens : int
        Maximum tokens per chunk (default 250).
    """

    def __init__(
        self,
        embedding_model=None,
        similarity_threshold: Optional[float] = None,
        min_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ):
        self._model = embedding_model
        self.similarity_threshold = (
            similarity_threshold or settings.chunking.similarity_threshold
        )
        self.min_tokens = min_tokens or settings.chunking.min_tokens
        self.max_tokens = max_tokens or settings.chunking.max_tokens

    def _get_model(self):
        """Lazy-load embedding model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(
                "Loading embedding model for chunking: {}",
                settings.models.embedding_model,
            )
            self._model = SentenceTransformer(
                settings.models.embedding_model,
                device=settings.models.device,
            )
        return self._model

    def _compute_similarities(self, sentences: list[str]) -> np.ndarray:
        """Compute cosine similarities between consecutive sentence pairs."""
        model = self._get_model()
        embeddings = model.encode(sentences, show_progress_bar=False)
        # Normalise
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        embeddings = embeddings / norms

        # Cosine similarity between consecutive sentences
        similarities = np.array([
            float(np.dot(embeddings[i], embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ])
        return similarities

    def chunk_text(
        self,
        text: str,
        source: str = "",
        domain: str = "general",
    ) -> list[Chunk]:
        """
        Split text into semantic chunks.

        Parameters
        ----------
        text : str
            Full document text.
        source : str
            Source identifier (e.g., filename).
        domain : str
            Domain tag for the document.

        Returns
        -------
        list[Chunk]
            List of semantic chunks.
        """
        sentences = _split_sentences(text)
        if not sentences:
            return []

        if len(sentences) == 1:
            return [
                Chunk(
                    text=sentences[0],
                    chunk_id=0,
                    source=source,
                    domain=domain,
                    token_count=_approximate_tokens(sentences[0]),
                )
            ]

        similarities = self._compute_similarities(sentences)

        # Group sentences into chunks
        chunks: list[Chunk] = []
        current_group: list[str] = [sentences[0]]
        current_tokens = _approximate_tokens(sentences[0])

        for i in range(1, len(sentences)):
            sent_tokens = _approximate_tokens(sentences[i])
            would_exceed_max = (current_tokens + sent_tokens) > self.max_tokens

            # Decide whether to continue or break
            if would_exceed_max and current_tokens >= self.min_tokens:
                # Current chunk is big enough and adding would exceed max → break
                chunks.append(self._make_chunk(
                    current_group, len(chunks), source, domain, current_tokens
                ))
                current_group = [sentences[i]]
                current_tokens = sent_tokens
            elif (
                similarities[i - 1] < self.similarity_threshold
                and current_tokens >= self.min_tokens
            ):
                # Topic shift detected and chunk is large enough → break
                chunks.append(self._make_chunk(
                    current_group, len(chunks), source, domain, current_tokens
                ))
                current_group = [sentences[i]]
                current_tokens = sent_tokens
            else:
                # Continue accumulating
                current_group.append(sentences[i])
                current_tokens += sent_tokens

        # Final chunk
        if current_group:
            chunks.append(self._make_chunk(
                current_group, len(chunks), source, domain, current_tokens
            ))

        logger.info(
            "Chunked '{}' → {} chunks (avg {} tokens)",
            source,
            len(chunks),
            int(np.mean([c.token_count for c in chunks])) if chunks else 0,
        )
        return chunks

    @staticmethod
    def _make_chunk(
        sentences: list[str],
        chunk_id: int,
        source: str,
        domain: str,
        token_count: int,
    ) -> Chunk:
        return Chunk(
            text=" ".join(sentences),
            chunk_id=chunk_id,
            source=source,
            domain=domain,
            token_count=token_count,
            metadata={"sentence_count": len(sentences)},
        )
