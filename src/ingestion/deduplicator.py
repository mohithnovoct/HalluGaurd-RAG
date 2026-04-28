"""
M1 — Deduplicator
==================
MinHash LSH-based near-duplicate detection and removal.
Uses Jaccard threshold 0.85 as specified in Section 2.2.1.
"""

from __future__ import annotations

from datasketch import MinHash, MinHashLSH
from loguru import logger

from src.config import settings
from src.ingestion.semantic_chunker import Chunk


def _text_to_shingles(text: str, k: int = 5) -> set[str]:
    """Convert text to a set of character k-shingles."""
    tokens = text.lower().split()
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def _create_minhash(shingles: set[str], num_perm: int = 128) -> MinHash:
    """Create a MinHash signature from a set of shingles."""
    m = MinHash(num_perm=num_perm)
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


def deduplicate_chunks(
    chunks: list[Chunk],
    threshold: float | None = None,
    num_perm: int = 128,
) -> list[Chunk]:
    """
    Remove near-duplicate chunks using MinHash LSH.

    Parameters
    ----------
    chunks : list[Chunk]
        Input chunks to deduplicate.
    threshold : float, optional
        Jaccard similarity threshold. Defaults to config value (0.85).
    num_perm : int
        Number of permutations for MinHash (higher = more accurate).

    Returns
    -------
    list[Chunk]
        Deduplicated chunks.
    """
    threshold = threshold or settings.chunking.dedup_jaccard_threshold
    if len(chunks) <= 1:
        return chunks

    logger.info(
        "Deduplicating {} chunks (Jaccard threshold={})...",
        len(chunks), threshold,
    )

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes: list[tuple[int, MinHash]] = []

    for i, chunk in enumerate(chunks):
        shingles = _text_to_shingles(chunk.text)
        if not shingles:
            minhashes.append((i, None))
            continue
        mh = _create_minhash(shingles, num_perm)
        minhashes.append((i, mh))

    # Insert into LSH and detect duplicates
    duplicate_indices: set[int] = set()

    for idx, mh in minhashes:
        if mh is None or idx in duplicate_indices:
            continue
        # Query for similar items already in the index
        key = f"chunk_{idx}"
        try:
            result = lsh.query(mh)
            if result:
                # This chunk is a duplicate of an earlier one — mark it
                duplicate_indices.add(idx)
                continue
            lsh.insert(key, mh)
        except ValueError:
            # Key already exists (shouldn't happen, but guard)
            pass

    deduplicated = [
        chunk for i, chunk in enumerate(chunks)
        if i not in duplicate_indices
    ]

    removed = len(chunks) - len(deduplicated)
    logger.info(
        "Deduplication complete: {} → {} chunks ({} duplicates removed)",
        len(chunks), len(deduplicated), removed,
    )
    return deduplicated
