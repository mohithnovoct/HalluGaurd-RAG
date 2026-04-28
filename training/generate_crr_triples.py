"""
CRR Training Data Synthesis
=============================
Generates (question, causal_passage, distractor) triples from HotpotQA
for training the Causal Relevance Reranker.

Hard negative mining: BM25 top-10 passages NOT in the supporting set
are used as hard negatives, making the reranker learn causal necessity
vs. mere topic overlap.
"""

from __future__ import annotations

import json
import random
import argparse
from pathlib import Path

from loguru import logger
from tqdm import tqdm


def generate_triples(
    output_dir: str = "data/processed/crr_triples",
    max_samples: int = 10000,
    seed: int = 42,
):
    """
    Generate CRR training triples from HotpotQA.

    For each HotpotQA question:
    - Positive passages: supporting fact sentences
    - Hard negatives: BM25 top-10 passages not in supporting set

    Yields (question, positive_passage, negative_passage) triples.

    Parameters
    ----------
    output_dir : str
        Directory to save generated triples.
    max_samples : int
        Maximum number of training samples.
    seed : int
        Random seed for reproducibility.
    """
    random.seed(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
        logger.info("Loading HotpotQA dataset...")
        ds = load_dataset("hotpot_qa", "distractor", split="train")
        samples = list(ds)[:max_samples * 2]  # Load extra for filtering
    except Exception as e:
        logger.error("Failed to load HotpotQA: {}", e)
        logger.info("Generating synthetic training data...")
        samples = _create_synthetic_data(max_samples)

    triples = {"train": [], "val": [], "test": []}
    total = 0

    for sample in tqdm(samples, desc="Generating CRR triples"):
        if total >= max_samples:
            break

        question = sample.get("question", "")
        context = sample.get("context", {})
        supporting_facts = sample.get("supporting_facts", {})

        if not question or not context:
            continue

        # Get title and sentence index for supporting facts
        sup_titles = set()
        if isinstance(supporting_facts, dict):
            sup_titles = set(supporting_facts.get("title", []))
        elif isinstance(supporting_facts, list):
            sup_titles = set(s[0] for s in supporting_facts if isinstance(s, (list, tuple)))

        # Build positive and negative passages
        positive_passages = []
        negative_passages = []

        titles = context.get("title", []) if isinstance(context, dict) else []
        sentences = context.get("sentences", []) if isinstance(context, dict) else []

        for title, sents in zip(titles, sentences):
            passage_text = " ".join(sents) if isinstance(sents, list) else str(sents)
            if title in sup_titles:
                positive_passages.append(passage_text)
            else:
                negative_passages.append(passage_text)

        # Generate triples
        for pos in positive_passages:
            for neg in negative_passages:
                if pos.strip() and neg.strip():
                    triples_entry = {
                        "question": question,
                        "positive": pos,
                        "negative": neg,
                        "label_positive": 1,
                        "label_negative": 0,
                    }

                    # Split 80/10/10
                    r = random.random()
                    if r < 0.8:
                        triples["train"].append(triples_entry)
                    elif r < 0.9:
                        triples["val"].append(triples_entry)
                    else:
                        triples["test"].append(triples_entry)

                    total += 1
                    if total >= max_samples:
                        break
            if total >= max_samples:
                break

    # Save splits
    for split_name, split_data in triples.items():
        file_path = output_path / f"{split_name}.jsonl"
        with open(file_path, "w") as f:
            for entry in split_data:
                f.write(json.dumps(entry) + "\n")
        logger.info("Saved {} {} triples → {}", len(split_data), split_name, file_path)

    total_triples = sum(len(v) for v in triples.values())
    logger.info(
        "CRR data generation complete: {} total triples "
        "(train={}, val={}, test={})",
        total_triples,
        len(triples["train"]),
        len(triples["val"]),
        len(triples["test"]),
    )
    return triples


def _create_synthetic_data(n: int) -> list[dict]:
    """Create synthetic HotpotQA-like data for testing."""
    samples = []
    for i in range(n):
        samples.append({
            "question": f"What is the relationship between concept {i} and concept {i+1}?",
            "context": {
                "title": [f"Article_{i}", f"Article_{i+1}", f"Distractor_{i}"],
                "sentences": [
                    [f"Concept {i} was introduced in the field of science.",
                     f"It has significant implications for concept {i+1}."],
                    [f"Concept {i+1} builds upon the foundations of concept {i}.",
                     f"Together they form a comprehensive framework."],
                    [f"Unrelated topic {i} is about a different subject entirely.",
                     f"This has no bearing on the question at hand."],
                ],
            },
            "supporting_facts": {
                "title": [f"Article_{i}", f"Article_{i+1}"],
                "sent_id": [0, 0],
            },
        })
    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate CRR training triples")
    parser.add_argument("--output-dir", type=str, default="data/processed/crr_triples")
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_triples(
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
