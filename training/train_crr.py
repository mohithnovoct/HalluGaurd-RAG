"""
CRR Model Training
===================
Fine-tune DeBERTa-v3-large cross-encoder on causal relevance objective.
Hyperparameters from Section 3.6: lr=2e-5, batch=32, epochs=3.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger
from tqdm import tqdm


class CRRDataset(Dataset):
    """Dataset for CRR training triples."""

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        path = Path(data_path)
        if path.exists():
            with open(path) as f:
                for line in f:
                    entry = json.loads(line.strip())
                    # Create positive pair
                    self.samples.append({
                        "question": entry["question"],
                        "passage": entry["positive"],
                        "label": 1,
                    })
                    # Create negative pair
                    self.samples.append({
                        "question": entry["question"],
                        "passage": entry["negative"],
                        "label": 0,
                    })

        logger.info("CRR dataset: {} samples from {}", len(self.samples), data_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        encoding = self.tokenizer(
            sample["question"],
            sample["passage"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(sample["label"], dtype=torch.float),
        }


def train_crr(
    data_dir: str = "data/processed/crr_triples",
    output_dir: str = "checkpoints/crr",
    model_name: str = "microsoft/deberta-v3-large",
    lr: float = 2e-5,
    batch_size: int = 32,
    epochs: int = 3,
    max_length: int = 512,
    device: str = "auto",
):
    """
    Train the Causal Relevance Reranker.

    Parameters
    ----------
    data_dir : str
        Directory containing train.jsonl, val.jsonl files.
    output_dir : str
        Directory to save the trained model checkpoint.
    model_name : str
        Base model for fine-tuning.
    lr : float
        Learning rate (default 2e-5 from report).
    batch_size : int
        Batch size (default 32 from report).
    epochs : int
        Number of training epochs (default 3 from report).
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
        "Training CRR: model={}, lr={}, batch={}, epochs={}, device={}, amp={}",
        model_name, lr, batch_size, epochs, device, use_amp,
    )

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1  # Binary classification with sigmoid
    )
    model.to(device)

    # Load datasets
    train_dataset = CRRDataset(f"{data_dir}/train.jsonl", tokenizer, max_length)
    val_dataset = CRRDataset(f"{data_dir}/val.jsonl", tokenizer, max_length)

    if len(train_dataset) == 0:
        logger.error("No training data found! Run generate_crr_triples.py first.")
        return

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()

    # Mixed-precision scaler for CUDA training
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Training loop
    best_val_loss = float("inf")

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
                logits = outputs.logits.squeeze(-1)
                loss = criterion(logits, labels)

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
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits.squeeze(-1)
                    loss = criterion(logits, labels)

                val_loss += loss.item()

                preds = (torch.sigmoid(logits) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_accuracy = val_correct / max(val_total, 1)

        logger.info(
            "Epoch {}/{}: train_loss={:.4f}, val_loss={:.4f}, val_acc={:.4f}",
            epoch + 1, epochs, avg_train_loss, avg_val_loss, val_accuracy,
        )

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_pretrained(output_path / "best")
            tokenizer.save_pretrained(output_path / "best")
            logger.info("Saved best model (val_loss={:.4f})", best_val_loss)

    # Save final model
    model.save_pretrained(output_path / "final")
    tokenizer.save_pretrained(output_path / "final")
    logger.info("Training complete. Models saved to {}", output_path)


def main():
    parser = argparse.ArgumentParser(description="Train CRR Reranker")
    parser.add_argument("--data-dir", type=str, default="data/processed/crr_triples")
    parser.add_argument("--output-dir", type=str, default="checkpoints/crr")
    parser.add_argument("--model", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train_crr(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
