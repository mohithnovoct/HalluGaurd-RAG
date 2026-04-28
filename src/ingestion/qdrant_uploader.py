"""
M1 — Qdrant Uploader
=====================
Creates a Qdrant collection and uploads embedded chunks.
Supports both Docker-based and in-memory Qdrant instances.
"""

from __future__ import annotations

import uuid
from typing import Optional

from loguru import logger

from src.config import settings
from src.ingestion.semantic_chunker import Chunk


class QdrantUploader:
    """
    Manages Qdrant collection creation and chunk upload.

    Parameters
    ----------
    collection_name : str, optional
        Name of the Qdrant collection. Defaults to config value.
    in_memory : bool, optional
        If True, use an in-memory Qdrant instance (no Docker needed).
    url : str, optional
        Qdrant server URL (only used if in_memory=False).
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        in_memory: Optional[bool] = None,
        url: Optional[str] = None,
        local_path: Optional[str] = None,
    ):
        self.collection_name = collection_name or settings.qdrant.collection
        self.in_memory = in_memory if in_memory is not None else settings.qdrant.in_memory
        self.url = url or settings.qdrant.url
        self.local_path = local_path or settings.qdrant.local_path
        self._client = None

    def _get_client(self):
        """Lazy-load Qdrant client."""
        if self._client is None:
            from qdrant_client import QdrantClient
            if self.in_memory:
                logger.info("Using in-memory Qdrant instance")
                self._client = QdrantClient(":memory:")
            else:
                from pathlib import Path
                path = Path(self.local_path)
                path.mkdir(parents=True, exist_ok=True)
                logger.info("Using local Qdrant storage at {}", path)
                self._client = QdrantClient(path=str(path))
        return self._client

    @property
    def client(self):
        return self._get_client()

    def create_collection(self, embedding_dim: int, recreate: bool = False):
        """
        Create or recreate a Qdrant collection.

        Parameters
        ----------
        embedding_dim : int
            Dimensionality of the embedding vectors.
        recreate : bool
            If True, delete existing collection and create fresh.
        """
        from qdrant_client.models import Distance, VectorParams

        client = self.client

        # Check if collection exists
        collections = [c.name for c in client.get_collections().collections]
        if self.collection_name in collections:
            if recreate:
                logger.warning("Deleting existing collection: {}", self.collection_name)
                client.delete_collection(self.collection_name)
            else:
                logger.info("Collection '{}' already exists", self.collection_name)
                return

        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
            ),
        )
        logger.info(
            "Created collection '{}' (dim={})",
            self.collection_name, embedding_dim,
        )

    def upload_chunks(
        self,
        chunks: list[Chunk],
        embeddings,
        batch_size: int = 100,
    ) -> int:
        """
        Upload embedded chunks to Qdrant.

        Parameters
        ----------
        chunks : list[Chunk]
            Text chunks to upload.
        embeddings : np.ndarray
            Embedding matrix of shape (len(chunks), embedding_dim).
        batch_size : int
            Upload batch size.

        Returns
        -------
        int
            Number of points uploaded.
        """
        from qdrant_client.models import PointStruct

        client = self.client
        points = []

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "domain": chunk.domain,
                    "chunk_id": chunk.chunk_id,
                    "token_count": chunk.token_count,
                    **chunk.metadata,
                },
            )
            points.append(point)

        # Upload in batches
        total_uploaded = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            total_uploaded += len(batch)
            logger.debug("Uploaded batch {}/{}", total_uploaded, len(points))

        logger.info(
            "Uploaded {} chunks to collection '{}'",
            total_uploaded, self.collection_name,
        )
        return total_uploaded

    def get_collection_info(self) -> dict:
        """Return collection statistics."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value if info.status else "unknown",
        }
