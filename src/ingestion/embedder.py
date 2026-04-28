"""
M1 — Embedder
==============
Generates dense vector embeddings for text chunks using a local
SentenceTransformer model (no paid API required).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger

from src.config import settings


class Embedder:
    """
    Text embedding generator using sentence-transformers.

    Uses ``sentence-transformers/all-MiniLM-L6-v2`` by default (384-d).
    Fully local — no API key or paid service needed.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model ID. Defaults to config setting.
    device : str, optional
        Torch device. Defaults to auto-detected.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.models.embedding_model
        self.device = device or settings.models.device
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: {} on {}", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def embedding_dim(self) -> int:
        """Return the dimensionality of embeddings."""
        model = self._load_model()
        return model.get_embedding_dimension()

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed a list of texts.

        Parameters
        ----------
        texts : list[str]
            Texts to embed.
        batch_size : int
            Encoding batch size.
        show_progress : bool
            Show progress bar.

        Returns
        -------
        np.ndarray
            Embedding matrix of shape (len(texts), embedding_dim).
        """
        if not texts:
            dim = self.embedding_dim
            logger.info("Embedded 0 texts → shape (0, {})", dim)
            return np.empty((0, dim), dtype=np.float32)

        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        logger.info("Embedded {} texts → shape {}", len(texts), embeddings.shape)
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        return self.embed_texts([query], show_progress=False)[0]
