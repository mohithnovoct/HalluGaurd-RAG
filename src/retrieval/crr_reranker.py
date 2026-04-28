"""
M2 — Causal Relevance Reranker (CRR)
======================================
Novel Contribution 1: Cross-encoder reranker that scores passages by
*causal necessity* rather than mere semantic similarity.

Uses DeBERTa-v3-large cross-encoder architecture. Falls back to the
pre-trained MS-MARCO cross-encoder when no custom CRR checkpoint
is available.
"""

from __future__ import annotations

from typing import Optional

import torch
from loguru import logger

from src.config import settings
from src.retrieval.dense_retriever import RetrievedPassage


class CausalRelevanceReranker:
    """
    Causal Relevance Reranking (CRR) — Novel Contribution 1.

    Standard dense retrievers rank passages by embedding cosine similarity,
    which measures topical overlap. CRR replaces this with a cross-encoder
    trained on *causal necessity*: whether the passage is required to answer
    the question, not just topically related.

    Architecture
    ------------
    - DeBERTa-v3-large cross-encoder (304M params)
    - Binary classification head: 1 if passage is causally necessary, 0 if
      it is a topic-adjacent distractor
    - Training objective: Binary cross-entropy on HotpotQA supporting-fact
      triples with hard BM25 negatives

    Novelty Distinction
    -------------------
    Standard cross-encoders (e.g., MS-MARCO) are trained on human relevance
    judgments — a blend of topical relevance and utility. CRR uses strictly
    *causal* supporting-fact labels, trained on multi-hop examples where
    distractors are intentionally topic-similar but causally unnecessary.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model ID or local checkpoint path.
    top_k : int, optional
        Number of passages to keep after reranking.
    device : str, optional
        Torch device.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        top_k: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.models.reranker_model
        self.top_k = top_k or settings.retrieval.rerank_top_k
        self.device = device or settings.models.device
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is not None:
            return

        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from src.device_utils import optimal_dtype

        logger.info("Loading CRR reranker: {} on {}", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        dtype = optimal_dtype(self.device)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("CRR reranker loaded (dtype={})", dtype)

    def _score_pairs(
        self, query: str, passages: list[RetrievedPassage]
    ) -> list[float]:
        """
        Score (query, passage) pairs with the cross-encoder.

        Returns a list of causal relevance scores (higher = more
        causally necessary).
        """
        self._load_model()

        pairs = [(query, p.text) for p in passages]
        scores = []

        # Process in batches to manage memory
        batch_size = 16
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i: i + batch_size]
            queries, texts = zip(*batch)

            inputs = self._tokenizer(
                list(queries),
                list(texts),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            # Use mixed-precision autocast on CUDA for faster inference
            autocast_device = "cuda" if "cuda" in str(self.device) else "cpu"
            with torch.no_grad(), torch.amp.autocast(device_type=autocast_device, enabled="cuda" in str(self.device)):
                outputs = self._model(**inputs)
                logits = outputs.logits

                # For cross-encoders with 1 output: use sigmoid
                # For 2+ outputs: take softmax of positive class
                if logits.shape[-1] == 1:
                    batch_scores = torch.sigmoid(logits.squeeze(-1))
                else:
                    batch_scores = torch.softmax(logits, dim=-1)[:, -1]

                scores.extend(batch_scores.cpu().tolist())

        return scores

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: Optional[int] = None,
    ) -> list[RetrievedPassage]:
        """
        Rerank passages by causal relevance to the query.

        Parameters
        ----------
        query : str
            User question.
        passages : list[RetrievedPassage]
            Candidate passages from first-stage retrieval.
        top_k : int, optional
            Number of top passages to return.

        Returns
        -------
        list[RetrievedPassage]
            Passages reranked by causal relevance score.
        """
        if not passages:
            return []

        k = top_k or self.top_k
        scores = self._score_pairs(query, passages)

        # Attach CRR score and sort
        for passage, score in zip(passages, scores):
            passage.metadata["crr_score"] = score
            passage.score = score  # Override retrieval score with CRR score

        reranked = sorted(passages, key=lambda p: p.score, reverse=True)[:k]

        logger.debug(
            "CRR reranked {} → {} passages (top score: {:.4f})",
            len(passages), len(reranked),
            reranked[0].score if reranked else 0,
        )
        return reranked
