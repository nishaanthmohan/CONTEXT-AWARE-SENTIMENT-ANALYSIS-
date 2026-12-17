"""Standalone, ready-to-run Google Colab training & evaluation script for DistilBERT.

Run on a Google Colab GPU runtime (T4 / L4 / A100):
    1. Upload either `Twitter_Data.csv` OR `train.csv` + `val.csv` + `test.csv`.
    2. Install deps if needed:
       pip install -q transformers accelerate torch pandas scikit-learn tqdm matplotlib seaborn
    3. Run:
       python colab_train.py --epochs 2 --batch-size 16 --lr 2e-5
    4. Download `distilbert_capstone_artifacts.zip` and extract into your local project root.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ID_TO_LABEL: dict[int, str] = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in ID_TO_LABEL.items()}
CLASS_NAMES = [ID_TO_LABEL[0], ID_TO_LABEL[1], ID_TO_LABEL[2]]

RAW_NUMERIC_TO_ID: dict[float, int] = {-1.0: 0, 0.0: 1, 1.0: 2}
RAW_STRING_TO_ID: dict[str, int] = {
    "negative": 0, "neg": 0, "-1": 0, "-1.0": 0,
    "neutral": 1, "neu": 1, "0": 1, "0.0": 1,
    "positive": 2, "pos": 2, "1": 2, "1.0": 2,
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def map_sentiment_value(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("Missing sentiment label.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if numeric in RAW_NUMERIC_TO_ID:
            return RAW_NUMERIC_TO_ID[numeric]
    norm = str(value).strip().lower()
    if norm in RAW_STRING_TO_ID:
        return RAW_STRING_TO_ID[norm]
    raise ValueError(f"Unsupported sentiment label: {value!r}")


def prepare_splits_from_raw(raw_csv: Path, processed_dir: Path, results_dir: Path, seed: int = 42) -> None:
    """Clean raw Twitter_Data.csv and write stratified 80/10/10 train/val/test CSVs."""
    df = pd.read_csv(raw_csv)
    lower_cols = {str(c).strip().lower(): str(c) for c in df.columns}
    text_col = next((lower_cols[c] for c in ("clean_text", "text", "comment", "tweet", "content") if c in lower_cols), None)
    label_col = next((lower_cols[c] for c in ("category", "sentiment", "label", "polarity") if c in lower_cols), None)
    if not text_col or not label_col:
        raise ValueError(f"Could not detect text/label columns in {list(df.columns)}")

    cleaned = df[[text_col, label_col]].dropna(subset=[text_col, label_col]).copy()
    cleaned["text"] = cleaned[text_col].astype(str).apply(lambda s: re.sub(r"[\r\n\t]+", " ", s).strip())
    cleaned = cleaned[cleaned["text"] != ""].copy()
    cleaned["label"] = cleaned[label_col].apply(map_sentiment_value).astype(int)
    cleaned["sentiment"] = cleaned["label"].map(ID_TO_LABEL)
    if cleaned["label"].nunique() < 3:
        raise ValueError("Dataset must contain all 3 classes (Negative, Neutral, Positive).")

    cleaned = cleaned.drop_duplicates(subset=["text", "label"]).copy()
    label_counts = cleaned.groupby("text")["label"].nunique()
    conflicts = label_counts[label_counts > 1].index
    if len(conflicts) > 0:
        cleaned = cleaned[~cleaned["text"].isin(conflicts)].copy()
    cleaned = cleaned[["text", "label", "sentiment"]].reset_index(drop=True)

    train_df, temp_df = train_test_split(cleaned, test_size=0.20, stratify=cleaned["label"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed)

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    results_dir.mkdir(parents=True, exist_ok=True)
    inspection = {
        "dataset_path": str(raw_csv),
        "raw_shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": [str(c) for c in df.columns],
        "text_column": text_col,
        "label_column": label_col,
        "cleaned_shape": [int(cleaned.shape[0]), int(cleaned.shape[1])],
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
    }
    (results_dir / "dataset_inspection.json").write_text(json.dumps(inspection, indent=2), encoding="utf-8")
    print(f"Prepared stratified splits in {processed_dir}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


class SentimentDataset(Dataset):
    """Tokenized PyTorch Dataset wrapping text comments and 0/1/2 labels."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_length: int = 128) -> None:
        self.labels = labels
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=False)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _load_model_compat(model_source: str | Path, **kwargs: Any) -> Any:
    try:
        return AutoModelForSequenceClassification.from_pretrained(model_source, use_kernels=False, **kwargs)
    except TypeError:
        return AutoModelForSequenceClassification.from_pretrained(model_source, **kwargs)


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, list[int], list[int], list[float]]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []

    for batch in loader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs, labels=labels)
        total_loss += float(outputs.loss.item()) * len(labels)
        probs = torch.softmax(outputs.logits, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        confidences.extend(max_probs.cpu().tolist())

    avg_loss = total_loss / max(len(y_true), 1)
    return avg_loss, y_true, y_pred, confidences


def resolve_dataset_files(project_root: Path, raw_csv: Path | None, seed: int) -> tuple[Path, Path, Path]:
    processed_dir = project_root / "dataset" / "processed"
    results_dir = project_root / "results"
    train_csv = processed_dir / "train.csv"
    val_csv = processed_dir / "val.csv"
    test_csv = processed_dir / "test.csv"

    # Support Colab root uploads (train.csv, val.csv, test.csv, or Twitter_Data.csv in cwd).
    for name in ("train.csv", "val.csv", "test.csv"):
        cwd_file = project_root / name
        if cwd_file.exists() and not (processed_dir / name).exists():
            processed_dir.mkdir(parents=True, exist_ok=True)
            cwd_file.replace(processed_dir / name)

    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        return train_csv, val_csv, test_csv

    candidate_raw = raw_csv or next(
        (p for p in (project_root / "dataset" / "Twitter_Data.csv", project_root / "Twitter_Data.csv") if p.exists()),
        None,
    )
    if candidate_raw is None or not candidate_raw.exists():
        raise FileNotFoundError(
            "Dataset not found. Place Twitter_Data.csv in dataset/ (or current dir), "
            "or place train.csv, val.csv, test.csv in dataset/processed/."
        )
    prepare_splits_from_raw(candidate_raw, processed_dir, results_dir, seed=seed)
    return train_csv, val_csv, test_csv


def run_colab_pipeline(
    project_root: Path,
    raw_csv: Path | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = 128,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    package_zip: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Running on device={device} | AMP={use_amp}")

    train_csv, val_csv, test_csv = resolve_dataset_files(project_root, raw_csv, seed)
    output_dir = project_root / "models" / "distilbert_sentiment"
    results_dir = project_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv).dropna(subset=["text", "label"]).copy()
    val_df = pd.read_csv(val_csv).dropna(subset=["text", "label"]).copy()
    test_df = pd.read_csv(test_csv).dropna(subset=["text", "label"]).copy()
    if max_train_samples:
        train_df = train_df.sample(n=min(max_train_samples, len(train_df)), random_state=seed).reset_index(drop=True)
    if max_val_samples:
        val_df = val_df.sample(n=min(max_val_samples, len(val_df)), random_state=seed).reset_index(drop=True)
    if max_test_samples:
        test_df = test_df.sample(n=min(max_test_samples, len(test_df)), random_state=seed).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = _load_model_compat(
        "distilbert-base-uncased",
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(device)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        SentimentDataset(train_df["text"].astype(str).tolist(), train_df["label"].astype(int).tolist(), tokenizer, max_length),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        SentimentDataset(val_df["text"].astype(str).tolist(), val_df["label"].astype(int).tolist(), tokenizer, max_length),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        SentimentDataset(test_df["text"].astype(str).tolist(), test_df["label"].astype(int).tolist(), tokenizer, max_length),
        batch_size=64,
        shuffle=False,
        collate_fn=collator,
        pin_memory=use_amp,
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model(**inputs, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            progress.set_postfix(train_loss=f"{running_loss / max(seen, 1):.4f}")

        val_loss, y_val_true, y_val_pred, _ = evaluate_loader(model, val_loader, device)
        val_acc = float(accuracy_score(y_val_true, y_val_pred))
        val_f1 = float(f1_score(y_val_true, y_val_pred, average="macro", zero_division=0))
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
        }
        history.append(record)
        print(f"Epoch {epoch}: {record}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"Saved improved model to {output_dir} (val_macro_f1={best_val_f1:.4f})")

    elapsed = round(time.time() - start_time, 2)
    train_summary = {
        "model_name": "distilbert-base-uncased",
        "device": str(device),
        "use_amp": use_amp,
        "max_length": max_length,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": lr,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "best_val_macro_f1": round(best_val_f1, 5),
        "elapsed_seconds": elapsed,
        "history": history,
    }
    (results_dir / "training_history.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    (output_dir / "training_config.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")

    # Evaluate best checkpoint on held-out test set
    best_model = _load_model_compat(output_dir).to(device)
    _, y_true, y_pred, confs = evaluate_loader(best_model, test_loader, device)
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report_txt = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("DistilBERT Sentiment Test Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(results_dir / "confusion_matrix.png", dpi=180)
    plt.close()

    (results_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    eval_df = test_df.copy()
    eval_df["predicted_label"] = y_pred
    eval_df["predicted_sentiment"] = [ID_TO_LABEL[i] for i in y_pred]
    eval_df["true_sentiment"] = [ID_TO_LABEL[i] for i in y_true]
    eval_df["confidence"] = np.round(confs, 4)
    eval_df.to_csv(results_dir / "test_predictions.csv", index=False)

    metrics_payload = {
        "test_samples": len(y_true),
        "device": str(device),
        "accuracy": round(acc, 5),
        "macro_precision": round(float(macro_p), 5),
        "macro_recall": round(float(macro_r), 5),
        "macro_f1": round(float(macro_f1), 5),
        "weighted_precision": round(float(weighted_p), 5),
        "weighted_recall": round(float(weighted_r), 5),
        "weighted_f1": round(float(weighted_f1), 5),
        "confusion_matrix_labels": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    (results_dir / "evaluation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nTest Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}\n")
    print(report_txt)

    if package_zip:
        zip_path = project_root / "distilbert_capstone_artifacts.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder in (output_dir, results_dir):
                for item in folder.rglob("*"):
                    if item.is_file() and item.suffix != ".db":
                        zf.write(item, arcname=item.relative_to(project_root))
        print(f"Packaged artifacts ready for local extraction: {zip_path}")

    return {"training": train_summary, "evaluation": metrics_payload}


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "notebooks" else Path.cwd()
    parser = argparse.ArgumentParser(description="Standalone Colab training & evaluation script for DistilBERT.")
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--raw-csv", type=Path, default=None, help="Optional path to raw Twitter_Data.csv")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    run_colab_pipeline(
        project_root=args.project_root,
        raw_csv=args.raw_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        package_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
