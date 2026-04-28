"""
M3 — Constrained Decoding with Source Anchoring (CDSA)
=======================================================
Novel Contribution 2: Custom LogitsProcessor that adjusts token-level
logits at each decoding step to maximise grounding in retrieved passages.

Tokens that continue a phrase present in the passage trie receive a
positive logit bonus (+λ); tokens that deviate from all trie paths
receive no adjustment.
"""

from __future__ import annotations

from typing import Optional

import torch
from loguru import logger

from src.config import settings
from src.generation.phrase_trie import PhraseTrie


class CDSALogitsProcessor:
    """
    Constrained Decoding with Source Anchoring — Novel Contribution 2.

    During generation, guides the model to draw phrases directly from
    retrieved passages rather than from parametric memory.

    How It Works
    ------------
    1. A phrase trie is built over all n-grams (n=3–8) from the top-5
       retrieved passages (see ``PhraseTrie``).
    2. At each decoding step, this processor:
       - Looks up the current generated prefix in the trie
       - Identifies which next-token IDs continue a valid trie path
       - Adds a logit bonus (+λ) to those token IDs
       - Tokens that deviate from all trie paths get no adjustment
    3. Each generated token is tagged with the passage ID it came from
       (if trie-grounded) or flagged as 'parametric'.

    Novelty
    -------
    Unlike hard lexical constraints (Hokamp & Liu, 2017), CDSA uses
    *soft* logit bonuses that guide but don't force the model, preserving
    fluency while increasing source grounding.

    Parameters
    ----------
    phrase_trie : PhraseTrie
        Pre-built trie over passage n-grams.
    lambda_bonus : float, optional
        Logit bonus for trie-continuing tokens (default 1.2).
    """

    def __init__(
        self,
        phrase_trie: PhraseTrie,
        lambda_bonus: Optional[float] = None,
    ):
        self.trie = phrase_trie
        self.lambda_bonus = lambda_bonus or settings.generation.cdsa_lambda
        self.provenance_log: list[dict] = []

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """
        Process logits at each decoding step.

        Parameters
        ----------
        input_ids : torch.LongTensor
            Shape (batch_size, seq_len). Token IDs generated so far.
        scores : torch.FloatTensor
            Shape (batch_size, vocab_size). Raw logits for next token.

        Returns
        -------
        torch.FloatTensor
            Adjusted logits.
        """
        batch_size = input_ids.shape[0]

        for b in range(batch_size):
            # Get the recent tokens as context for trie lookup
            recent_ids = input_ids[b, -self.trie.ngram_max:].tolist()

            # Find which next tokens continue a trie path
            continuations = self.trie.get_continuations(recent_ids)

            if continuations:
                # Apply logit bonus to trie-continuing tokens
                for token_id, passage_id in continuations.items():
                    if token_id < scores.shape[-1]:
                        scores[b, token_id] += self.lambda_bonus

        return scores

    def log_token_provenance(
        self,
        token_id: int,
        generated_ids: list[int],
    ) -> dict:
        """
        Determine and log whether a generated token is source-grounded.

        Parameters
        ----------
        token_id : int
            The generated token ID.
        generated_ids : list[int]
            All previously generated token IDs.

        Returns
        -------
        dict
            Provenance info: {token_id, grounded, passage_id}.
        """
        recent = generated_ids[-(self.trie.ngram_max - 1):]
        continuations = self.trie.get_continuations(recent)

        if token_id in continuations:
            entry = {
                "token_id": token_id,
                "grounded": True,
                "passage_id": continuations[token_id],
            }
        else:
            entry = {
                "token_id": token_id,
                "grounded": False,
                "passage_id": "parametric",
            }

        self.provenance_log.append(entry)
        return entry

    def get_source_grounding_score(self) -> float:
        """
        Compute Source Grounding Score (SGS).

        SGS = # grounded tokens / # total content tokens

        Returns
        -------
        float
            Fraction of tokens that are trie-grounded.
        """
        if not self.provenance_log:
            return 0.0
        grounded = sum(1 for e in self.provenance_log if e["grounded"])
        return grounded / len(self.provenance_log)

    def reset(self):
        """Clear provenance log for a new generation."""
        self.provenance_log = []
