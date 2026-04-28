"""
NLI Classifier Fine-tuning
============================
Fine-tune DeBERTa NLI on MNLI + FEVER + domain-specific data.
Hyperparameters from Section 3.6: lr=1e-5, batch=16, epochs=5.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger
from tqdm import tqdm


# NLI label mapping
LABEL_MAP = {"entailment": 2, "neutral": 1, "contradiction": 0}
LABEL_NAMES = {0: "contradiction", 1: "neutral", 2: "entailment"}


class NLIDataset(Dataset):
    """Dataset for NLI fine-tuning."""

    def __init__(self, data, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = data
        logger.info("NLI dataset: {} samples", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        encoding = self.tokenizer(
            sample["premise"],
            sample["hypothesis"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(sample["label"], dtype=torch.long),
        }


def load_mnli(max_samples: int = None) -> list[dict]:
    """Load MNLI dataset from HuggingFace."""
    try:
        from datasets import load_dataset
        logger.info("Loading MNLI dataset...")
        ds = load_dataset("multi_nli", split="train")
        samples = []
        for item in ds:
            if max_samples and len(samples) >= max_samples:
                break
            label = item.get("label", -1)
            if label in (0, 1, 2):
                samples.append({
                    "premise": item["premise"],
                    "hypothesis": item["hypothesis"],
                    "label": label,
                })
        return samples
    except Exception as e:
        logger.error("Failed to load MNLI: {}", e)
        return []


def load_fever(max_samples: int = None) -> list[dict]:
    """Load FEVER dataset and reformat for NLI."""
    try:
        from datasets import load_dataset
        logger.info("Loading FEVER dataset...")
        ds = load_dataset("fever", "v1.0", split="train")
        fever_label_map = {
            "SUPPORTS": 2,       # entailment
            "REFUTES": 0,        # contradiction
            "NOT ENOUGH INFO": 1  # neutral
        }
        samples = []
        for item in ds:
            if max_samples and len(samples) >= max_samples:
                break
            label_str = item.get("label", "")
            if label_str in fever_label_map:
                samples.append({
                    "premise": item.get("claim", ""),
                    "hypothesis": item.get("claim", ""),
                    "label": fever_label_map[label_str],
                })
        return samples
    except Exception as e:
        logger.error("Failed to load FEVER: {}", e)
        return []


def load_domain_data(data_path: str) -> list[dict]:
    """Load domain-specific manually annotated NLI data."""
    path = Path(data_path)
    if not path.exists():
        logger.warning("Domain data file not found: {}", path)
        return []

    samples = []
    with open(path) as f:
        for line in f:
            entry = json.loads(line.strip())
            samples.append({
                "premise": entry["passage"],
                "hypothesis": entry["claim"],
                "label": LABEL_MAP.get(entry["label"], 1),
            })
    logger.info("Loaded {} domain NLI samples", len(samples))
    return samples


def train_nli(
    output_dir: str = "checkpoints/nli",
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    lr: float = 1e-5,
    batch_size: int = 16,
    epochs: int = 5,
    max_mnli: int = 50000,
    max_fever: int = 50000,
    domain_data_path: str = "data/processed/domain_nli.jsonl",
    device: str = "auto",
):
    """
    Fine-tune NLI classifier on combined MNLI + FEVER + domain data.

    Parameters
    ----------
    output_dir : str
        Directory to save model checkpoint.
    model_name : str
        Base NLI model to fine-tune.
    lr : float
        Learning rate (default 1e-5 from report).
    batch_size : int
        Batch size (default 16 from report).
    epochs : int
        Number of epochs (default 5 from report).
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    # Resolve device (CUDA → MPS → CPU)
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    use_amp = "cuda" in device  # AMP only supported on CUDA

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Training NLI: model={}, lr={}, batch={}, epochs={}, device={}, amp={}",
        model_name, lr, batch_size, epochs, device, use_amp,
    )

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3
    )
    model.to(device)

    # Combine datasets
    all_data = []
    all_data.extend(load_mnli(max_mnli))
    all_data.extend(load_fever(max_fever))
    all_data.extend(load_domain_data(domain_data_path))

    if not all_data:
        logger.error("No training data available!")
        return

    # Split 90/10
    import random
    random.seed(42)
    random.shuffle(all_data)
    split_idx = int(0.9 * len(all_data))
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]

    train_dataset = NLIDataset(train_data, tokenizer)
    val_dataset = NLIDataset(val_data, tokenizer)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    # Mixed-precision scaler for CUDA training
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_train_loss = total_loss / max(num_batches, 1)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

                preds = outputs.logits.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)

        logger.info(
            "Epoch {}/{}: train_loss={:.4f}, val_acc={:.4f}",
            epoch + 1, epochs, avg_train_loss, val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(output_path / "best")
            tokenizer.save_pretrained(output_path / "best")
            logger.info("Saved best model (val_acc={:.4f})", best_val_acc)

    model.save_pretrained(output_path / "final")
    tokenizer.save_pretrained(output_path / "final")
    logger.info("NLI training complete. Best val_acc={:.4f}", best_val_acc)


def main():
    parser = argparse.ArgumentParser(description="Train NLI Classifier")
    parser.add_argument("--output-dir", type=str, default="checkpoints/nli")
    parser.add_argument("--model", type=str, default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-mnli", type=int, default=50000)
    parser.add_argument("--max-fever", type=int, default=50000)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train_nli(
        output_dir=args.output_dir,
        model_name=args.model,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_mnli=args.max_mnli,
        max_fever=args.max_fever,
        device=args.device,
    )


if __name__ == "__main__":
    main()
