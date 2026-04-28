"""
Evaluation Metrics
===================
All standard and novel metrics from Section 4 of the report:

Standard:  ROUGE-L, Exact Match, BERTScore-F1
Novel:     Citation Accuracy, NLI Entailment Rate, ECE, SGS,
           Self-Repair Convergence Rate
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
from loguru import logger


# ─── Standard Metrics ───────────────────────────────────────────────────────

def compute_rouge_l(prediction: str, reference: str) -> float:
    """
    Compute ROUGE-L F1 score.

    ROUGE-L measures the longest common subsequence (LCS) between
    the prediction and reference, capturing sentence-level similarity.
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return scores["rougeL"].fmeasure
    except ImportError:
        logger.warning("rouge_score not installed — returning 0.0")
        return 0.0


def compute_exact_match(prediction: str, reference: str) -> float:
    """
    Compute Exact Match (EM) score.

    String equality after lowercasing and punctuation removal.
    Returns 1.0 for exact match, 0.0 otherwise.
    """
    def normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
        text = " ".join(text.split())
        return text.strip()

    return 1.0 if normalize(prediction) == normalize(reference) else 0.0


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
) -> dict[str, float]:
    """
    Compute BERTScore-F1.

    Measures semantic similarity using contextual embeddings.
    Returns average precision, recall, and F1 across all pairs.
    """
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(
            predictions, references,
            model_type=model_type,
            verbose=False,
        )
        return {
            "precision": float(P.mean()),
            "recall": float(R.mean()),
            "f1": float(F1.mean()),
        }
    except ImportError:
        logger.warning("bert_score not installed — returning zeros")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}


# ─── Novel / Domain-Specific Metrics ────────────────────────────────────────

def compute_citation_accuracy(
    answer: str,
    passages: list[dict],
    nli_classifier=None,
) -> float:
    """
    Citation Accuracy: fraction of source citations in the answer that
    are factually supported by the cited passage.

    Extracts citation references (e.g., [Source 1]) from the answer,
    finds the cited passage, and runs NLI to verify.
    """
    # Extract citations like [Source 1], [Source 2], etc.
    citation_pattern = r'\[Source\s+(\d+)\]'
    citations = re.findall(citation_pattern, answer)

    if not citations:
        return 0.0

    if nli_classifier is None:
        from src.verification.nli_classifier import NLIClassifier, NLILabel
        nli_classifier = NLIClassifier()
    else:
        from src.verification.nli_classifier import NLILabel

    correct = 0
    total = len(citations)

    # Split answer into sentences and match citations
    sentences = re.split(r'(?<=[.!?])\s+', answer)

    for cite_num in citations:
        idx = int(cite_num) - 1  # Convert to 0-based index

        if idx >= len(passages):
            continue

        passage = passages[idx]
        passage_text = passage.get("text", "")

        # Find the sentence containing this citation
        cited_sentence = ""
        for sent in sentences:
            if f"[Source {cite_num}]" in sent:
                # Remove the citation itself for NLI
                cited_sentence = re.sub(r'\[Source\s+\d+\]', '', sent).strip()
                break

        if cited_sentence and passage_text:
            result = nli_classifier.classify(passage_text, cited_sentence)
            if result.label == NLILabel.ENTAILED:
                correct += 1

    return correct / total if total > 0 else 0.0


def compute_nli_entailment_rate(
    claims: list[str],
    passages: list[dict],
    nli_classifier=None,
) -> float:
    """
    NLI Entailment Rate: fraction of atomic claims that are ENTAILED
    by retrieved passages.
    """
    if not claims:
        return 0.0

    if nli_classifier is None:
        from src.verification.nli_classifier import NLIClassifier, NLILabel
        nli_classifier = NLIClassifier()
    else:
        from src.verification.nli_classifier import NLILabel

    results = nli_classifier.verify_claims(claims, passages)
    entailed = sum(1 for r in results if r.label == NLILabel.ENTAILED)
    return entailed / len(claims)


def compute_ece(
    confidences: list[float],
    accuracies: list[float],
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE).

    Measures how well confidence scores predict actual correctness.
    ECE = weighted mean |confidence − accuracy| over bins.

    Parameters
    ----------
    confidences : list[float]
        Model confidence scores for each prediction.
    accuracies : list[float]
        Binary (0/1) correctness labels for each prediction.
    n_bins : int
        Number of bins for the reliability diagram.
    """
    if not confidences or not accuracies:
        return 0.0

    confidences = np.array(confidences)
    accuracies = np.array(accuracies)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_count = mask.sum()

        if bin_count > 0:
            bin_accuracy = accuracies[mask].mean()
            bin_confidence = confidences[mask].mean()
            ece += (bin_count / len(confidences)) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def compute_source_grounding_score(provenance_log: list[dict]) -> float:
    """
    Source Grounding Score (SGS): fraction of content-bearing generated
    tokens traceable to a retrieved passage.
    """
    if not provenance_log:
        return 0.0

    from src.generation.provenance_tracker import ProvenanceTracker
    tracker = ProvenanceTracker()
    report = tracker.build_report(provenance_log)
    return report.source_grounding_score


def compute_self_repair_convergence(
    verification_report,
) -> float:
    """
    Self-Repair Convergence Rate: fraction of NEUTRAL/CONTRADICTED claims
    successfully repaired within max iterations.
    """
    return verification_report.convergence_rate


# ─── Aggregate Evaluator ────────────────────────────────────────────────────

def evaluate_sample(
    prediction: str,
    reference: str,
    claims: Optional[list[str]] = None,
    passages: Optional[list[dict]] = None,
    provenance_log: Optional[list[dict]] = None,
    confidence: float = 0.5,
    is_correct: bool = False,
) -> dict:
    """
    Compute all metrics for a single prediction-reference pair.

    Returns a dict with all metric values.
    """
    results = {
        "rouge_l": compute_rouge_l(prediction, reference),
        "exact_match": compute_exact_match(prediction, reference),
    }

    if claims and passages:
        results["nli_entailment_rate"] = compute_nli_entailment_rate(
            claims, passages
        )
        results["citation_accuracy"] = compute_citation_accuracy(
            prediction, passages
        )

    if provenance_log:
        results["source_grounding_score"] = compute_source_grounding_score(
            provenance_log
        )

    return results


def evaluate_batch(
    predictions: list[str],
    references: list[str],
) -> dict:
    """
    Compute aggregate metrics over a batch of predictions.
    """
    rouge_scores = [
        compute_rouge_l(p, r) for p, r in zip(predictions, references)
    ]
    em_scores = [
        compute_exact_match(p, r) for p, r in zip(predictions, references)
    ]

    bert_scores = compute_bertscore(predictions, references)

    return {
        "rouge_l_mean": float(np.mean(rouge_scores)),
        "rouge_l_std": float(np.std(rouge_scores)),
        "exact_match_mean": float(np.mean(em_scores)),
        "bertscore_f1": bert_scores["f1"],
        "num_samples": len(predictions),
    }
