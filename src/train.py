"""Fine-tune DistilBERT (distilbert-base-uncased) for 3-class sentiment classification."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.preprocess import ID_TO_LABEL, LABEL_TO_ID

DEFAULT_MODEL_NAME = "distilbert-base-uncased"


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentimentDataset(Dataset):
    """Tokenized PyTorch Dataset wrapping text comments and 0/1/2 sentiment labels."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_length: int = 128) -> None:
        self.labels = labels
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _load_split(csv_path: Path, max_samples: int | None = None, seed: int = 42) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed split file not found: {csv_path}. Run 'python -m src.preprocess' first."
        )
    df = pd.read_csv(csv_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Split file {csv_path} must contain columns {required}, found {list(df.columns)}")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    return df


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute loss, accuracy, and macro F1 on a validation DataLoader."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for batch in dataloader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs, labels=labels)
        total_loss += float(outputs.loss.item()) * len(labels)
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return {"loss": avg_loss, "accuracy": acc, "macro_f1": macro_f1}


def train_model(
    train_csv: Path,
    val_csv: Path,
    output_dir: Path,
    results_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = 128,
    batch_size: int = 16,
    epochs: int = 2,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> dict[str, Any]:
    """Fine-tune DistilBERT and save the best checkpoint by validation macro F1."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_df = _load_split(train_csv, max_samples=max_train_samples, seed=seed)
    val_df = _load_split(val_csv, max_samples=max_val_samples, seed=seed)

    print(f"Device: {device} (AMP={use_amp})")
    print(f"Loading tokenizer & base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    load_kwargs: dict[str, Any] = {
        "num_labels": len(ID_TO_LABEL),
        "id2label": ID_TO_LABEL,
        "label2id": LABEL_TO_ID,
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, use_kernels=False, **load_kwargs
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
    model.to(device)

    train_dataset = SentimentDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, max_length=max_length
    )
    val_dataset = SentimentDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, max_length=max_length
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=use_amp,
    )

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)

        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            batch_count = len(labels)
            running_loss += float(loss.item()) * batch_count
            seen += batch_count
            progress.set_postfix(train_loss=f"{running_loss / max(seen, 1):.4f}")

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate_epoch(model, val_loader, device)
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"Saved improved checkpoint to {output_dir} (val_macro_f1={best_val_f1:.4f})")

    elapsed_sec = round(time.time() - start_time, 2)
    summary = {
        "model_name": model_name,
        "device": str(device),
        "use_amp": use_amp,
        "max_length": max_length,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "best_val_macro_f1": round(best_val_f1, 5),
        "elapsed_seconds": elapsed_sec,
        "history": history,
    }
    (results_dir / "training_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "training_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for 3-class sentiment.")
    parser.add_argument("--train-csv", type=Path, default=project_root / "dataset" / "processed" / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=project_root / "dataset" / "processed" / "val.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "models" / "distilbert_sentiment"
    )
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    summary = train_model(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
