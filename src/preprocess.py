"""Dataset inspection, validation, cleaning, label mapping, and stratified splitting."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

ID_TO_LABEL: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in ID_TO_LABEL.items()}

RAW_NUMERIC_TO_ID: dict[float, int] = {
    -1.0: 0,
    0.0: 1,
    1.0: 2,
}

RAW_STRING_TO_ID: dict[str, int] = {
    "negative": 0,
    "neg": 0,
    "-1": 0,
    "-1.0": 0,
    "neutral": 1,
    "neu": 1,
    "0": 1,
    "0.0": 1,
    "positive": 2,
    "pos": 2,
    "1": 2,
    "1.0": 2,
}

CANDIDATE_TEXT_COLUMNS = ("clean_text", "text", "comment", "tweet", "content")
CANDIDATE_LABEL_COLUMNS = ("category", "sentiment", "label", "polarity")


class DatasetValidationError(ValueError):
    """Raised when the input dataset is missing, malformed, or lacks valid labels."""


@dataclass
class DatasetReport:
    """Structured summary of dataset inspection and cleaning results."""

    dataset_path: str
    raw_shape: tuple[int, int]
    columns: list[str]
    text_column: str
    label_column: str
    missing_values: dict[str, int]
    raw_duplicate_rows: int
    raw_label_distribution: dict[str, int]
    dropped_missing_rows: int
    dropped_empty_text_rows: int
    dropped_duplicate_rows: int
    dropped_conflicting_text_rows: int
    cleaned_shape: tuple[int, int]
    cleaned_label_distribution: dict[str, int]
    split_sizes: dict[str, int]
    split_distributions: dict[str, dict[str, int]]


def preprocess_comment_for_inference(text: Any) -> str:
    """Normalize a single live comment while preserving punctuation, emojis, and negation.

    Raises:
        ValueError: If the comment is None, non-string, or empty/whitespace-only.
    """
    if text is None or not isinstance(text, str):
        raise ValueError("Comment must be a non-empty string.")
    # Collapse line breaks/tabs into single spaces while keeping wording, casing, and emojis intact.
    cleaned = re.sub(r"[\r\n\t]+", " ", text).strip()
    if not cleaned:
        raise ValueError("Comment cannot be empty or whitespace-only.")
    return cleaned


def detect_columns(
    df: pd.DataFrame,
    text_col: str | None = None,
    label_col: str | None = None,
) -> tuple[str, str]:
    """Identify and validate the text and sentiment label columns in a DataFrame."""
    columns = list(df.columns)
    lower_to_actual = {str(col).strip().lower(): str(col) for col in columns}

    if text_col is not None:
        if text_col not in columns:
            raise DatasetValidationError(
                f"Specified text column '{text_col}' not found. Available columns: {columns}"
            )
        resolved_text = text_col
    else:
        resolved_text = next(
            (lower_to_actual[c] for c in CANDIDATE_TEXT_COLUMNS if c in lower_to_actual),
            "",
        )
        if not resolved_text:
            raise DatasetValidationError(
                f"Could not auto-detect a text column from {CANDIDATE_TEXT_COLUMNS}. "
                f"Available columns: {columns}"
            )

    if label_col is not None:
        if label_col not in columns:
            raise DatasetValidationError(
                f"Specified label column '{label_col}' not found. Available columns: {columns}"
            )
        resolved_label = label_col
    else:
        resolved_label = next(
            (lower_to_actual[c] for c in CANDIDATE_LABEL_COLUMNS if c in lower_to_actual),
            "",
        )
        if not resolved_label:
            raise DatasetValidationError(
                f"Could not auto-detect a sentiment label column from {CANDIDATE_LABEL_COLUMNS}. "
                f"Available columns: {columns}"
            )

    return resolved_text, resolved_label


def map_sentiment_value(value: Any) -> int:
    """Map a single raw dataset label into internal class IDs (0=Negative, 1=Neutral, 2=Positive)."""
    if pd.isna(value):
        raise DatasetValidationError("Encountered missing sentiment label during mapping.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if numeric in RAW_NUMERIC_TO_ID:
            return RAW_NUMERIC_TO_ID[numeric]

    normalized = str(value).strip().lower()
    if normalized in RAW_STRING_TO_ID:
        return RAW_STRING_TO_ID[normalized]

    raise DatasetValidationError(
        f"Unsupported sentiment label '{value}'. Expected values representing -1/0/1 "
        "or Negative/Neutral/Positive."
    )


def load_and_clean_dataset(
    csv_path: str | Path,
    text_col: str | None = None,
    label_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect, validate, clean, and map a sentiment CSV dataset to 3 classes."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DatasetValidationError(f"Dataset path is not a file: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise DatasetValidationError(f"Dataset file is empty: {path}")

    raw_shape = (int(df.shape[0]), int(df.shape[1]))
    columns = [str(c) for c in df.columns]
    resolved_text, resolved_label = detect_columns(df, text_col=text_col, label_col=label_col)

    missing_values = {str(col): int(df[col].isna().sum()) for col in df.columns}
    raw_duplicate_rows = int(df.duplicated().sum())
    raw_dist_series = df[resolved_label].value_counts(dropna=False)
    raw_label_distribution = {
        ("NaN" if pd.isna(k) else str(k)): int(v) for k, v in raw_dist_series.items()
    }

    # Step 1: Drop rows missing text or label.
    before_missing = len(df)
    cleaned = df[[resolved_text, resolved_label]].dropna(subset=[resolved_text, resolved_label]).copy()
    dropped_missing_rows = before_missing - len(cleaned)

    # Step 2: Preserve wording/emojis/punctuation while removing empty/whitespace-only texts.
    cleaned["text"] = cleaned[resolved_text].astype(str).apply(
        lambda s: re.sub(r"[\r\n\t]+", " ", s).strip()
    )
    before_empty = len(cleaned)
    cleaned = cleaned[cleaned["text"] != ""].copy()
    dropped_empty_text_rows = before_empty - len(cleaned)

    # Step 3: Map raw sentiment labels without inventing missing classes.
    cleaned["label"] = cleaned[resolved_label].apply(map_sentiment_value).astype(int)
    cleaned["sentiment"] = cleaned["label"].map(ID_TO_LABEL)

    present_classes = set(cleaned["label"].unique().tolist())
    if len(present_classes) < 3:
        present_names = [ID_TO_LABEL[c] for c in sorted(present_classes)]
        missing_names = [ID_TO_LABEL[c] for c in sorted(set(ID_TO_LABEL) - present_classes)]
        raise DatasetValidationError(
            f"Dataset only contains classes {present_names} and is missing {missing_names}. "
            "Do not invent synthetic labels; please use a legitimate 3-class dataset "
            "(for example, Twitter_Data.csv or TweetEval sentiment)."
        )

    # Step 4: Drop exact (text, label) duplicates and remove texts with conflicting labels.
    before_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["text", "label"]).copy()
    dropped_duplicate_rows = before_dup - len(cleaned)

    label_counts_per_text = cleaned.groupby("text")["label"].nunique()
    conflicting_texts = label_counts_per_text[label_counts_per_text > 1].index
    before_conflict = len(cleaned)
    if len(conflicting_texts) > 0:
        cleaned = cleaned[~cleaned["text"].isin(conflicting_texts)].copy()
    dropped_conflicting_text_rows = before_conflict - len(cleaned)

    cleaned = cleaned[["text", "label", "sentiment"]].reset_index(drop=True)

    cleaned_counts = cleaned["sentiment"].value_counts().to_dict()
    cleaned_label_distribution = {
        label: int(cleaned_counts.get(label, 0)) for label in ID_TO_LABEL.values()
    }

    project_root = Path(__file__).resolve().parent.parent
    try:
        display_path = path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        display_path = path.name

    metadata: dict[str, Any] = {
        "dataset_path": display_path,
        "raw_shape": raw_shape,
        "columns": columns,
        "text_column": resolved_text,
        "label_column": resolved_label,
        "missing_values": missing_values,
        "raw_duplicate_rows": raw_duplicate_rows,
        "raw_label_distribution": raw_label_distribution,
        "dropped_missing_rows": int(dropped_missing_rows),
        "dropped_empty_text_rows": int(dropped_empty_text_rows),
        "dropped_duplicate_rows": int(dropped_duplicate_rows),
        "dropped_conflicting_text_rows": int(dropped_conflicting_text_rows),
        "cleaned_shape": (int(cleaned.shape[0]), int(cleaned.shape[1])),
        "cleaned_label_distribution": cleaned_label_distribution,
    }
    return cleaned, metadata


def stratified_split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned dataset into stratified train (80%), validation (10%), and test (10%) sets."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
    if "label" not in df.columns or "text" not in df.columns:
        raise DatasetValidationError("DataFrame must contain 'text' and 'label' columns.")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["label"],
        random_state=random_state,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_splits_and_report(
    csv_path: str | Path,
    output_dir: str | Path,
    report_path: str | Path | None = None,
    text_col: str | None = None,
    label_col: str | None = None,
    random_state: int = 42,
) -> DatasetReport:
    """Run full dataset inspection, cleaning, 80/10/10 splitting, and persist artifacts."""
    cleaned_df, meta = load_and_clean_dataset(csv_path, text_col=text_col, label_col=label_col)
    train_df, val_df, test_df = stratified_split_dataset(cleaned_df, random_state=random_state)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)

    def _dist(split_df: pd.DataFrame) -> dict[str, int]:
        counts = split_df["sentiment"].value_counts().to_dict()
        return {label: int(counts.get(label, 0)) for label in ID_TO_LABEL.values()}

    report = DatasetReport(
        dataset_path=meta["dataset_path"],
        raw_shape=meta["raw_shape"],
        columns=meta["columns"],
        text_column=meta["text_column"],
        label_column=meta["label_column"],
        missing_values=meta["missing_values"],
        raw_duplicate_rows=meta["raw_duplicate_rows"],
        raw_label_distribution=meta["raw_label_distribution"],
        dropped_missing_rows=meta["dropped_missing_rows"],
        dropped_empty_text_rows=meta["dropped_empty_text_rows"],
        dropped_duplicate_rows=meta["dropped_duplicate_rows"],
        dropped_conflicting_text_rows=meta["dropped_conflicting_text_rows"],
        cleaned_shape=meta["cleaned_shape"],
        cleaned_label_distribution=meta["cleaned_label_distribution"],
        split_sizes={
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        split_distributions={
            "train": _dist(train_df),
            "val": _dist(val_df),
            "test": _dist(test_df),
        },
    )

    if report_path is not None:
        r_path = Path(report_path)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    return report


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Inspect, clean, and split the sentiment dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "dataset" / "Twitter_Data.csv",
        help="Path to raw CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "dataset" / "processed",
        help="Directory to write train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=project_root / "results" / "dataset_inspection.json",
        help="Path to write JSON inspection report.",
    )
    parser.add_argument("--text-col", type=str, default=None, help="Optional text column override.")
    parser.add_argument("--label-col", type=str, default=None, help="Optional label column override.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split.")
    args = parser.parse_args()

    report = save_splits_and_report(
        csv_path=args.input,
        output_dir=args.output_dir,
        report_path=args.report,
        text_col=args.text_col,
        label_col=args.label_col,
        random_state=args.seed,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
