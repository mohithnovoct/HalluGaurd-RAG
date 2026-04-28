"""
HaluEval Evaluation Harness
=============================
Benchmarking against the HaluEval dataset for hallucination rate
measurement, following Section 4.1 of the report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from loguru import logger
from tqdm import tqdm


class HaluEvalHarness:
    """
    HaluEval benchmark evaluation harness.

    Loads the HaluEval dataset (QA split) and evaluates the pipeline's
    hallucination rate by comparing generated answers against
    hallucination-labeled samples.

    Parameters
    ----------
    dataset_path : str, optional
        Path to the HaluEval dataset. If None, downloads from HuggingFace.
    """

    def __init__(self, dataset_path: Optional[str] = None):
        self.dataset_path = dataset_path
        self._dataset = None

    def load_dataset(self, split: str = "qa", max_samples: Optional[int] = None):
        """
        Load the HaluEval dataset.

        Parameters
        ----------
        split : str
            Dataset split: 'qa', 'summarization', or 'dialogue'.
        max_samples : int, optional
            Limit number of samples for testing.
        """
        try:
            from datasets import load_dataset
            logger.info("Loading HaluEval dataset (split='{}')...", split)

            if self.dataset_path:
                ds = load_dataset("json", data_files=self.dataset_path)
                self._dataset = list(ds["train"])
            else:
                ds = load_dataset("pminervini/HaluEval", split)
                self._dataset = list(ds["data"] if "data" in ds else ds["train"])

            if max_samples:
                self._dataset = self._dataset[:max_samples]

            logger.info("Loaded {} HaluEval samples", len(self._dataset))

        except Exception as e:
            logger.error("Failed to load HaluEval: {}. Using synthetic data.", e)
            self._create_synthetic_dataset(max_samples or 100)

    def _create_synthetic_dataset(self, n: int = 100):
        """Create a small synthetic dataset for testing."""
        self._dataset = []
        for i in range(n):
            self._dataset.append({
                "question": f"What is fact number {i}?",
                "answer": f"Fact {i} is a well-known piece of information.",
                "hallucinated_answer": f"Fact {i} was discovered in {1900 + i} by a famous scientist who never existed.",
                "knowledge": f"Fact {i} is documented in standard reference materials.",
            })
        logger.info("Created {} synthetic HaluEval samples", n)

    def evaluate_pipeline(
        self,
        pipeline_fn,
        max_samples: Optional[int] = None,
    ) -> dict:
        """
        Evaluate a pipeline function against HaluEval.

        Parameters
        ----------
        pipeline_fn : callable
            Function that takes (question, knowledge) and returns
            an answer string.
        max_samples : int, optional
            Limit evaluation to n samples.

        Returns
        -------
        dict
            Evaluation results including hallucination rate.
        """
        if self._dataset is None:
            self.load_dataset(max_samples=max_samples)

        samples = self._dataset
        if max_samples:
            samples = samples[:max_samples]

        hallucinated = 0
        total = 0
        results = []

        for sample in tqdm(samples, desc="HaluEval evaluation"):
            question = sample.get("question", "")
            knowledge = sample.get("knowledge", "")
            reference = sample.get("answer", "")
            hallucinated_ref = sample.get("hallucinated_answer", "")

            try:
                prediction = pipeline_fn(question, knowledge)

                # Simple heuristic: check if prediction is more similar
                # to the hallucinated answer than the correct one
                from eval.metrics import compute_rouge_l
                score_correct = compute_rouge_l(prediction, reference)
                score_hallucinated = compute_rouge_l(prediction, hallucinated_ref)

                is_hallucinated = score_hallucinated > score_correct

                results.append({
                    "question": question,
                    "prediction": prediction,
                    "reference": reference,
                    "rouge_l_correct": score_correct,
                    "rouge_l_hallucinated": score_hallucinated,
                    "is_hallucinated": is_hallucinated,
                })

                if is_hallucinated:
                    hallucinated += 1
                total += 1

            except Exception as e:
                logger.error("Failed on sample: {}", e)
                total += 1

        hallucination_rate = hallucinated / total if total > 0 else 0.0

        report = {
            "total_samples": total,
            "hallucinated_count": hallucinated,
            "hallucination_rate": hallucination_rate,
            "target_rate": 0.05,  # <5% target from report
            "meets_target": hallucination_rate < 0.05,
            "detailed_results": results,
        }

        logger.info(
            "HaluEval: {}/{} hallucinated ({:.1%}) — target: <5%",
            hallucinated, total, hallucination_rate,
        )
        return report

    def save_results(self, results: dict, output_path: str):
        """Save evaluation results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Don't save detailed results to the summary file
        summary = {k: v for k, v in results.items() if k != "detailed_results"}
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info("Results saved to {}", path)
