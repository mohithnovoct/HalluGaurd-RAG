"""
M4 — NLI Classifier
=====================
DeBERTa-based Natural Language Inference classifier that labels
(passage, claim) pairs as ENTAILED, NEUTRAL, or CONTRADICTED.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from dataclasses import dataclass

import torch
from loguru import logger

from src.config import settings


class NLILabel(str, Enum):
    """NLI verdict labels."""
    ENTAILED = "ENTAILED"
    NEUTRAL = "NEUTRAL"
    CONTRADICTED = "CONTRADICTED"


@dataclass
class NLIResult:
    """Result of NLI classification for a single claim."""
    claim: str
    label: NLILabel
    confidence: float
    best_passage: str
    passage_id: str = ""
    probabilities: dict = None

    def __post_init__(self):
        if self.probabilities is None:
            self.probabilities = {}


class NLIClassifier:
    """
    NLI classifier for claim-level verification.

    Uses ``cross-encoder/nli-deberta-v3-base`` to classify whether
    a given passage ENTAILS, is NEUTRAL to, or CONTRADICTS a claim.

    The model outputs three logits corresponding to:
    - Class 0: CONTRADICTION
    - Class 1: NEUTRAL
    - Class 2: ENTAILMENT

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model ID.
    device : str, optional
        Torch device.
    """

    # Label mapping for DeBERTa NLI models
    _LABEL_MAP = {
        0: NLILabel.CONTRADICTED,
        1: NLILabel.NEUTRAL,
        2: NLILabel.ENTAILED,
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.models.nli_model
        self.device = device or settings.models.device
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load the NLI model."""
        if self._model is not None:
            return

        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from src.device_utils import optimal_dtype

        logger.info("Loading NLI classifier: {} on {}", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        dtype = optimal_dtype(self.device)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("NLI classifier loaded (dtype={})", dtype)

    def classify(
        self,
        passage: str,
        claim: str,
    ) -> NLIResult:
        """
        Classify a (passage, claim) pair.

        Parameters
        ----------
        passage : str
            The evidence passage (premise).
        claim : str
            The atomic claim to verify (hypothesis).

        Returns
        -------
        NLIResult
            Classification result with label and confidence.
        """
        self._load()

        inputs = self._tokenizer(
            passage,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)

        # Use mixed-precision autocast on CUDA for faster inference
        autocast_device = "cuda" if "cuda" in str(self.device) else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=autocast_device, enabled="cuda" in str(self.device)):
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]

        predicted_idx = probs.argmax().item()
        label = self._LABEL_MAP.get(predicted_idx, NLILabel.NEUTRAL)
        confidence = probs[predicted_idx].item()

        probabilities = {
            NLILabel.CONTRADICTED.value: probs[0].item(),
            NLILabel.NEUTRAL.value: probs[1].item(),
            NLILabel.ENTAILED.value: probs[2].item(),
        }

        return NLIResult(
            claim=claim,
            label=label,
            confidence=confidence,
            best_passage=passage[:200],
            probabilities=probabilities,
        )

    def verify_claims(
        self,
        claims: list[str],
        passages: list[dict],
    ) -> list[NLIResult]:
        """
        Verify multiple claims against the best matching passages.

        For each claim, the most relevant passage is selected using
        BM25-like word overlap scoring within the passage set.

        Parameters
        ----------
        claims : list[str]
            Atomic claims to verify.
        passages : list[dict]
            Retrieved passages (must have ``text`` key).

        Returns
        -------
        list[NLIResult]
            NLI results for each claim.
        """
        results = []

        for claim in claims:
            # Find best matching passage by word overlap
            best_passage, best_pid = self._find_best_passage(claim, passages)

            result = self.classify(best_passage, claim)
            result.passage_id = best_pid

            results.append(result)
            logger.debug(
                "Claim '{}...' → {} ({:.2%})",
                claim[:50], result.label.value, result.confidence,
            )

        return results

    @staticmethod
    def _find_best_passage(
        claim: str,
        passages: list[dict],
    ) -> tuple[str, str]:
        """
        Find the passage with highest word overlap with the claim.
        Simple BM25-like heuristic within the passage set.
        """
        if not passages:
            return "", ""

        claim_words = set(claim.lower().split())
        best_score = -1
        best_passage = passages[0].get("text", "")
        best_pid = passages[0].get("passage_id", "0")

        for p in passages:
            text = p.get("text", "")
            passage_words = set(text.lower().split())
            overlap = len(claim_words & passage_words)
            if overlap > best_score:
                best_score = overlap
                best_passage = text
                best_pid = p.get("passage_id", "")

        return best_passage, best_pid
