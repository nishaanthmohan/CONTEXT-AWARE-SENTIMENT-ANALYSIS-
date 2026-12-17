"""SQLite persistence and analytics aggregation helpers for live stream comments."""

from __future__ import annotations

from contextlib import closing
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class SentimentStorage:
    """Stores predicted live comments in SQLite for persistence and analytics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stream_comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comment_id TEXT,
                    author TEXT,
                    comment TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_negative REAL NOT NULL,
                    prob_neutral REAL NOT NULL,
                    prob_positive REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def insert_records(self, records: list[dict[str, Any]]) -> None:
        """Insert a list of predicted comment dictionaries into SQLite."""
        if not records:
            return
        rows = [
            (
                r.get("comment_id", ""),
                r.get("author", "Viewer"),
                r["comment"],
                r["sentiment"],
                float(r["confidence"]),
                float(r["probabilities"]["Negative"]),
                float(r["probabilities"]["Neutral"]),
                float(r["probabilities"]["Positive"]),
                r["timestamp"],
                r.get("source", "Unknown"),
                1 if r.get("is_simulated", True) else 0,
            )
            for r in records
        ]
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                INSERT INTO stream_comments (
                    comment_id, author, comment, sentiment, confidence,
                    prob_negative, prob_neutral, prob_positive,
                    timestamp, source, is_simulated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def load_all(self) -> pd.DataFrame:
        """Return all stored comments as a DataFrame."""
        with closing(self._connect()) as conn:
            df = pd.read_sql_query("SELECT * FROM stream_comments ORDER BY id ASC", conn)
        return df

    def clear(self) -> None:
        """Delete all stored live comments."""
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM stream_comments")


def compute_sentiment_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate sentiment counts and percentages for dashboard metric cards."""
    if df.empty or "sentiment" not in df.columns:
        return {
            "total": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "neutral_pct": 0.0,
        }

    counts = df["sentiment"].value_counts().to_dict()
    total = int(len(df))
    positive = int(counts.get("Positive", 0))
    negative = int(counts.get("Negative", 0))
    neutral = int(counts.get("Neutral", 0))
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "positive_pct": round((positive / total) * 100.0, 1) if total else 0.0,
        "negative_pct": round((negative / total) * 100.0, 1) if total else 0.0,
        "neutral_pct": round((neutral / total) * 100.0, 1) if total else 0.0,
    }


def generate_creator_insights(df: pd.DataFrame, recent_window: int = 10) -> list[str]:
    """Generate factual, data-driven creator insights strictly supported by observed rows."""
    summary = compute_sentiment_summary(df)
    total = summary["total"]
    if total == 0:
        return ["Start the stream to collect comments and generate audience sentiment insights."]

    insights: list[str] = []
    pos_pct = summary["positive_pct"]
    neg_pct = summary["negative_pct"]
    neu_pct = summary["neutral_pct"]

    if pos_pct > max(neg_pct, neu_pct):
        insights.append(
            f"Audience sentiment is mostly positive ({pos_pct:.1f}% across {total} comments)."
        )
    elif neg_pct > max(pos_pct, neu_pct):
        insights.append(
            f"Negative sentiment leads the stream ({neg_pct:.1f}% across {total} comments); review viewer feedback."
        )
    elif neu_pct > max(pos_pct, neg_pct):
        insights.append(
            f"Neutral comments dominate the current stream ({neu_pct:.1f}% across {total} comments)."
        )
    else:
        insights.append(
            f"Audience reactions are evenly split across {total} comments "
            f"(+{pos_pct:.1f}% / -{neg_pct:.1f}% / ~{neu_pct:.1f}%)."
        )

    if total >= recent_window * 2:
        earlier = df.iloc[:-recent_window]
        recent = df.iloc[-recent_window:]
        earlier_summary = compute_sentiment_summary(earlier)
        recent_summary = compute_sentiment_summary(recent)

        neg_delta = recent_summary["negative_pct"] - earlier_summary["negative_pct"]
        pos_delta = recent_summary["positive_pct"] - earlier_summary["positive_pct"]

        if neg_delta >= 10.0:
            insights.append(
                f"Negative comments increased in the last {recent_window} comments "
                f"({recent_summary['negative_pct']:.1f}% vs {earlier_summary['negative_pct']:.1f}% earlier)."
            )
        if pos_delta >= 10.0:
            insights.append(
                f"Positive reactions increased in the last {recent_window} comments "
                f"({recent_summary['positive_pct']:.1f}% vs {earlier_summary['positive_pct']:.1f}% earlier)."
            )

    if "confidence" in df.columns:
        avg_conf = float(df["confidence"].mean()) * 100.0
        insights.append(f"Average DistilBERT prediction confidence across observed comments is {avg_conf:.1f}%.")

    return insights
