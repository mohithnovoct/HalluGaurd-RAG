"""
M4 — Claim Extractor
=====================
Decomposes generated answers into atomic propositions (one fact per
claim) using FLAN-T5. This is the first step of the CLNLV-SR pipeline.

Example:
    Input:  "Einstein was born in 1879 in Ulm, Germany"
    Output: ["Einstein was born in 1879",
             "Einstein was born in Ulm, Germany"]
"""

from __future__ import annotations

from typing import Optional

import torch
from loguru import logger

from src.config import settings


class ClaimExtractor:
    """
    Atomic claim extractor using FLAN-T5.

    Splits a candidate answer into individual factual propositions
    that can be independently verified by the NLI classifier.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model ID for the claim extractor.
    device : str, optional
        Torch device.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.models.claim_extractor_model
        self.device = device or settings.models.device
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load the T5 model."""
        if self._model is not None:
            return

        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from src.device_utils import optimal_dtype

        logger.info("Loading claim extractor: {} on {}", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        dtype = optimal_dtype(self.device)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("Claim extractor loaded (dtype={})", dtype)

    def extract_claims(
        self,
        answer: str,
        question: Optional[str] = None,
    ) -> list[str]:
        """
        Decompose an answer into atomic claims.

        Parameters
        ----------
        answer : str
            The generated answer text.
        question : str, optional
            The original question (provides context for decomposition).

        Returns
        -------
        list[str]
            List of atomic factual claims.
        """
        self._load()

        # Build prompt for claim decomposition
        if question:
            prompt = (
                f"Break the following answer into individual factual claims. "
                f"Each claim should be a single, independently verifiable "
                f"statement.\n\n"
                f"Question: {question}\n"
                f"Answer: {answer}\n\n"
                f"Claims (one per line):"
            )
        else:
            prompt = (
                f"Break the following text into individual factual claims. "
                f"Each claim should be a single, independently verifiable "
                f"statement.\n\n"
                f"Text: {answer}\n\n"
                f"Claims (one per line):"
            )

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        ).to(self.device)

        # Use mixed-precision autocast on CUDA for faster inference
        autocast_device = "cuda" if "cuda" in str(self.device) else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=autocast_device, enabled="cuda" in str(self.device)):
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=256,
                num_beams=4,
                early_stopping=True,
            )

        decoded = self._tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse the output into individual claims
        claims = self._parse_claims(decoded, answer)

        logger.debug(
            "Extracted {} claims from answer ({} chars)",
            len(claims), len(answer),
        )
        return claims

    @staticmethod
    def _parse_claims(model_output: str, original_answer: str) -> list[str]:
        """
        Parse model output into a clean list of claims.

        Falls back to sentence-level splitting if the model output
        is not well-structured.
        """
        # Try parsing numbered or bulleted claims
        lines = model_output.strip().split("\n")
        claims = []

        for line in lines:
            line = line.strip()
            # Remove numbering (1., 2., -, *, etc.)
            if line and line[0].isdigit():
                line = line.lstrip("0123456789.)- ").strip()
            elif line.startswith(("-", "*", "•")):
                line = line.lstrip("-*• ").strip()

            if line and len(line) > 5:  # Filter out noise
                claims.append(line)

        # Fallback: if model didn't decompose well, split by sentences
        if len(claims) <= 1:
            import re
            sentences = re.split(r'(?<=[.!?])\s+', original_answer)
            claims = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]

        return claims if claims else [original_answer]
