"""
M3 — Phrase Trie
=================
Efficient trie data structure built over n-grams (n=3–8 tokens)
from retrieved passages. Used by CDSA to identify which generated
tokens can be grounded in source passages.
"""

from __future__ import annotations

from typing import Optional
from dataclasses import dataclass, field

from loguru import logger

from src.config import settings


@dataclass
class TrieNode:
    """A single node in the phrase trie."""
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    passage_ids: list[str] = field(default_factory=list)


class PhraseTrie:
    """
    Trie over token-level n-grams extracted from retrieved passages.

    At inference time, all n-grams (n = 3–8 tokens) from the top-5
    retrieved passages are inserted. The trie enables O(1) per-token
    lookups to determine whether the next generated token continues
    a phrase found in a source passage.

    Parameters
    ----------
    ngram_min : int
        Minimum n-gram length (default 3).
    ngram_max : int
        Maximum n-gram length (default 8).
    """

    def __init__(
        self,
        ngram_min: Optional[int] = None,
        ngram_max: Optional[int] = None,
    ):
        self.ngram_min = ngram_min or settings.generation.cdsa_ngram_min
        self.ngram_max = ngram_max or settings.generation.cdsa_ngram_max
        self.root = TrieNode()
        self._num_ngrams = 0

    def build_from_passages(
        self,
        passages: list[dict],
        tokenizer,
    ):
        """
        Build the trie from passage texts.

        Parameters
        ----------
        passages : list[dict]
            Each dict must have ``text`` and ``passage_id`` keys.
        tokenizer
            HuggingFace tokenizer to convert text to token IDs.
        """
        self.root = TrieNode()
        self._num_ngrams = 0

        for passage in passages:
            text = passage["text"]
            pid = passage.get("passage_id", "unknown")

            # Tokenise the passage
            token_ids = tokenizer.encode(text, add_special_tokens=False)

            # Extract all n-grams of length ngram_min..ngram_max
            for n in range(self.ngram_min, self.ngram_max + 1):
                for start in range(len(token_ids) - n + 1):
                    ngram = token_ids[start: start + n]
                    self._insert(ngram, pid)

        logger.info(
            "Phrase trie built: {} n-grams from {} passages",
            self._num_ngrams, len(passages),
        )

    def _insert(self, token_ids: list[int], passage_id: str):
        """Insert a token ID sequence into the trie."""
        node = self.root
        for tid in token_ids:
            if tid not in node.children:
                node.children[tid] = TrieNode()
            node = node.children[tid]
        if not node.is_end:
            self._num_ngrams += 1
        node.is_end = True
        if passage_id not in node.passage_ids:
            node.passage_ids.append(passage_id)

    def get_continuations(self, prefix_token_ids: list[int]) -> dict[int, str]:
        """
        Given the current generated prefix, return token IDs that
        continue a valid trie path and the passage they come from.

        Parameters
        ----------
        prefix_token_ids : list[int]
            Recent token IDs forming a partial n-gram.

        Returns
        -------
        dict[int, str]
            Mapping of valid continuation token ID → passage_id.
            Empty dict if no continuations exist.
        """
        # Try all suffix windows of the prefix that could be trie prefixes
        continuations: dict[int, str] = {}

        for window_size in range(
            min(len(prefix_token_ids), self.ngram_max - 1), 0, -1
        ):
            window = prefix_token_ids[-window_size:]
            node = self.root
            valid = True
            for tid in window:
                if tid in node.children:
                    node = node.children[tid]
                else:
                    valid = False
                    break

            if valid:
                # All children of this node are valid continuations
                for child_tid, child_node in node.children.items():
                    if child_tid not in continuations:
                        pid = (
                            child_node.passage_ids[0]
                            if child_node.passage_ids
                            else "unknown"
                        )
                        continuations[child_tid] = pid

        return continuations

    def contains_ngram(self, token_ids: list[int]) -> bool:
        """Check if an exact n-gram exists in the trie."""
        node = self.root
        for tid in token_ids:
            if tid not in node.children:
                return False
            node = node.children[tid]
        return node.is_end

    @property
    def num_ngrams(self) -> int:
        return self._num_ngrams
