"""Real-time sentiment prediction using the saved fine-tuned DistilBERT model."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocess import ID_TO_LABEL, preprocess_comment_for_inference


class ModelNotReadyError(RuntimeError):
    """Raised when the trained model directory is missing or fails to load."""


@dataclass
class PredictionResult:
    """Structured prediction output for a single live-stream comment."""

    comment: str
    cleaned_comment: str
    label_id: int
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    timestamp: str


HF_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_huggingface_repo_id(source: str | Path) -> bool:
    """Return True when `source` looks like a Hugging Face Hub `owner/model` ID rather than a local path."""
    if isinstance(source, Path):
        return False
    text = str(source).strip()
    if not text or "\\" in text or text.startswith((".", "/")) or ":" in text:
        return False
    if text.startswith("models/"):
        return False
    return bool(HF_REPO_ID_PATTERN.fullmatch(text))


class SentimentPredictor:
    """Loads a saved fine-tuned DistilBERT model once and serves fast inference."""

    def __init__(self, model_dir: str | Path, max_length: int = 128) -> None:
        self.model_source = str(model_dir).strip()
        self.model_dir = Path(model_dir)
        self.max_length = max_length

        if self.model_dir.exists():
            if not self.model_dir.is_dir():
                raise ModelNotReadyError(f"Model path '{self.model_dir}' is not a directory.")
            required_files = ["config.json"]
            missing = [f for f in required_files if not (self.model_dir / f).exists()]
            if missing:
                raise ModelNotReadyError(
                    f"Model directory '{self.model_dir}' is incomplete (missing: {missing})."
                )
            load_target: str | Path = self.model_dir
        elif is_huggingface_repo_id(model_dir):
            load_target = self.model_source
        else:
            raise ModelNotReadyError(
                f"Trained model directory not found at '{self.model_dir}'. "
                "Please run training first (`python -m src.train`), place a saved model there, "
                "or set SENTIMENT_MODEL_SOURCE to a Hugging Face Hub model ID."
            )

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(load_target)
            try:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    load_target, use_kernels=False
                )
            except TypeError:
                self.model = AutoModelForSequenceClassification.from_pretrained(load_target)
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:  # pragma: no cover - defensive loading guard
            raise ModelNotReadyError(
                f"Failed to load DistilBERT model from '{load_target}': {exc}"
            ) from exc

    @torch.no_grad()
    def predict_one(self, comment: str, timestamp: str | None = None) -> PredictionResult:
        """Preprocess and classify a single comment with confidence and timestamp."""
        cleaned = preprocess_comment_for_inference(comment)
        ts = timestamp or datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        logits = self.model(**encoded).logits
        probs_tensor = torch.softmax(logits, dim=-1).squeeze(0).cpu()

        label_id = int(torch.argmax(probs_tensor).item())
        confidence = float(probs_tensor[label_id].item())
        probabilities = {
            ID_TO_LABEL[idx]: round(float(probs_tensor[idx].item()), 4)
            for idx in sorted(ID_TO_LABEL)
        }

        return PredictionResult(
            comment=comment,
            cleaned_comment=cleaned,
            label_id=label_id,
            sentiment=ID_TO_LABEL[label_id],
            confidence=round(confidence, 4),
            probabilities=probabilities,
            timestamp=ts,
        )

    @torch.no_grad()
    def predict_batch(self, comments: list[str]) -> list[PredictionResult]:
        """Classify a batch of comments efficiently in a single forward pass."""
        if not comments:
            return []

        cleaned_list = [preprocess_comment_for_inference(c) for c in comments]
        ts = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

        encoded = self.tokenizer(
            cleaned_list,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        logits = self.model(**encoded).logits
        probs_tensor = torch.softmax(logits, dim=-1).cpu()

        results: list[PredictionResult] = []
        for raw, cleaned, row_probs in zip(comments, cleaned_list, probs_tensor):
            label_id = int(torch.argmax(row_probs).item())
            confidence = float(row_probs[label_id].item())
            probabilities = {
                ID_TO_LABEL[idx]: round(float(row_probs[idx].item()), 4)
                for idx in sorted(ID_TO_LABEL)
            }
            results.append(
                PredictionResult(
                    comment=raw,
                    cleaned_comment=cleaned,
                    label_id=label_id,
                    sentiment=ID_TO_LABEL[label_id],
                    confidence=round(confidence, 4),
                    probabilities=probabilities,
                    timestamp=ts,
                )
            )
        return results


class StreamContextTracker:
    """Optional stream-level rolling window context tracker (separate from DistilBERT).

    DistilBERT classifies each comment independently using bidirectional attention over
    tokens in that single comment. This lightweight tracker summarizes recent stream
    mood across the last `window_size` comments and flags low-confidence borderline
    predictions without altering the underlying DistilBERT probabilities.
    """

    def __init__(self, window_size: int = 12) -> None:
        self.window_size = max(1, window_size)
        self._recent_sentiments: deque[str] = deque(maxlen=self.window_size)

    def observe(self, prediction: PredictionResult) -> dict[str, Any]:
        """Record a comment prediction and return rolling stream-context metadata."""
        self._recent_sentiments.append(prediction.sentiment)
        counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
        for s in self._recent_sentiments:
            counts[s] += 1

        total = len(self._recent_sentiments)
        dominant = max(counts, key=lambda k: counts[k])
        is_borderline = prediction.confidence < 0.55

        note = (
            f"Borderline confidence ({prediction.confidence:.0%}); recent {total}-comment window leans {dominant}"
            if is_borderline
            else f"Confident comment-level prediction; recent {total}-comment window leans {dominant}"
        )
        return {
            "window_count": total,
            "window_dominant_sentiment": dominant,
            "window_counts": counts,
            "is_borderline": is_borderline,
            "context_note": note,
        }

    def reset(self) -> None:
        self._recent_sentiments.clear()


def prediction_to_dict(result: PredictionResult) -> dict[str, Any]:
    """Convert a PredictionResult dataclass into a plain dictionary."""
    return asdict(result)
