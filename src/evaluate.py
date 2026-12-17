"""Evaluate the fine-tuned DistilBERT sentiment model on the held-out test set."""

from __future__ import annotations

import argparse
import json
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
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.preprocess import ID_TO_LABEL
from src.train import SentimentDataset

CLASS_NAMES = [ID_TO_LABEL[0], ID_TO_LABEL[1], ID_TO_LABEL[2]]


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Render and save a labeled 3x3 confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title("DistilBERT Sentiment Test Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


@torch.no_grad()
def evaluate_model(
    model_dir: Path,
    test_csv: Path,
    results_dir: Path,
    batch_size: int = 64,
    max_length: int = 128,
    max_test_samples: int | None = None,
) -> dict[str, Any]:
    """Run test-set inference and generate accuracy, precision, recall, F1, and confusion matrix."""
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Trained model directory not found: {model_dir}. Run 'python -m src.train' first."
        )
    if not test_csv.exists():
        raise FileNotFoundError(
            f"Test CSV not found: {test_csv}. Run 'python -m src.preprocess' first."
        )

    df = pd.read_csv(test_csv).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    if max_test_samples is not None and max_test_samples < len(df):
        df = df.sample(n=max_test_samples, random_state=42).reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False)
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    dataset = SentimentDataset(df["text"].tolist(), df["label"].tolist(), tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []

    for batch in tqdm(loader, desc="Evaluating test set"):
        labels = batch["labels"]
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)

        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
        confidences.extend(max_probs.cpu().tolist())

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report_text = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    results_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_plot(cm, results_dir / "confusion_matrix.png")
    (results_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    eval_df = df.copy()
    eval_df["predicted_label"] = y_pred
    eval_df["predicted_sentiment"] = [ID_TO_LABEL[idx] for idx in y_pred]
    eval_df["true_sentiment"] = [ID_TO_LABEL[idx] for idx in y_true]
    eval_df["confidence"] = np.round(confidences, 4)
    eval_df.to_csv(results_dir / "test_predictions.csv", index=False)

    metrics_payload: dict[str, Any] = {
        "test_samples": len(y_true),
        "device": str(device),
        "accuracy": round(accuracy, 5),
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
    (results_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metrics_payload


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned DistilBERT on test data.")
    parser.add_argument(
        "--model-dir", type=Path, default=project_root / "models" / "distilbert_sentiment"
    )
    parser.add_argument(
        "--test-csv", type=Path, default=project_root / "dataset" / "processed" / "test.csv"
    )
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    metrics = evaluate_model(
        model_dir=args.model_dir,
        test_csv=args.test_csv,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_test_samples=args.max_test_samples,
    )
    print(f"Test Samples: {metrics['test_samples']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score: {metrics['macro_f1']:.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):", metrics["confusion_matrix_labels"])
    print(np.array(metrics["confusion_matrix"]))
    print("\nClassification Report:\n")
    print((args.results_dir / "classification_report.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
