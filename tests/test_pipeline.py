"""Automated unit and integration tests for preprocessing, storage, live stream, and prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.live_comments import SimulatedLiveCommentGenerator
from src.predict import (
    ModelNotReadyError,
    PredictionResult,
    SentimentPredictor,
    StreamContextTracker,
    is_huggingface_repo_id,
)
from src.security import (
    ensure_local_tls_certificate,
    load_api_key_securely,
    sanitize_log_message,
    verify_tls_pair,
)
from src.preprocess import (
    DatasetValidationError,
    load_and_clean_dataset,
    map_sentiment_value,
    preprocess_comment_for_inference,
    stratified_split_dataset,
)
from src.storage import SentimentStorage, compute_sentiment_summary, generate_creator_insights
from src.youtube_live import YouTubeAPIError, YouTubeLiveChatCollector, extract_video_id


def test_preprocess_comment_preserves_context_and_rejects_empty() -> None:
    text = "  Not bad at all!! Great stream 🔥\nKeep it up  "
    assert preprocess_comment_for_inference(text) == "Not bad at all!! Great stream 🔥 Keep it up"

    with pytest.raises(ValueError):
        preprocess_comment_for_inference("   \n\t ")
    with pytest.raises(ValueError):
        preprocess_comment_for_inference(None)


def test_map_sentiment_value_maps_to_0_1_2() -> None:
    assert map_sentiment_value(-1) == 0
    assert map_sentiment_value(-1.0) == 0
    assert map_sentiment_value(0) == 1
    assert map_sentiment_value(0.0) == 1
    assert map_sentiment_value(1) == 2
    assert map_sentiment_value(1.0) == 2
    assert map_sentiment_value("Negative") == 0
    assert map_sentiment_value("Neutral") == 1
    assert map_sentiment_value("Positive") == 2

    with pytest.raises(DatasetValidationError):
        map_sentiment_value("UnknownLabel")


def test_load_clean_and_split_handles_errors_and_ratios(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_and_clean_dataset(missing_file)

    bad_cols_csv = tmp_path / "bad_cols.csv"
    pd.DataFrame({"foo": ["hi"], "bar": [1]}).to_csv(bad_cols_csv, index=False)
    with pytest.raises(DatasetValidationError):
        load_and_clean_dataset(bad_cols_csv)

    two_class_csv = tmp_path / "two_class.csv"
    pd.DataFrame({"clean_text": ["good", "bad"], "category": [1, -1]}).to_csv(two_class_csv, index=False)
    with pytest.raises(DatasetValidationError, match="Do not invent synthetic labels"):
        load_and_clean_dataset(two_class_csv)

    rows = []
    for i in range(30):
        rows.append((f"neg comment {i}", -1))
        rows.append((f"neu comment {i}", 0))
        rows.append((f"pos comment {i}", 1))
    rows.append((None, 1))
    rows.append(("   ", 0))
    rows.append(("pos comment 0", 1))  # duplicate

    valid_csv = tmp_path / "valid.csv"
    pd.DataFrame(rows, columns=["clean_text", "category"]).to_csv(valid_csv, index=False)

    cleaned, meta = load_and_clean_dataset(valid_csv)
    assert len(cleaned) == 90
    assert set(cleaned["label"].unique()) == {0, 1, 2}
    assert meta["dropped_missing_rows"] == 1
    assert meta["dropped_empty_text_rows"] == 1
    assert meta["dropped_duplicate_rows"] == 1

    train_df, val_df, test_df = stratified_split_dataset(cleaned)
    assert len(train_df) == 72
    assert len(val_df) == 9
    assert len(test_df) == 9
    assert train_df["label"].value_counts().to_dict() == {0: 24, 1: 24, 2: 24}


def test_storage_aggregation_and_insights(tmp_path: Path) -> None:
    db_path = tmp_path / "test_comments.db"
    storage = SentimentStorage(db_path)

    empty_summary = compute_sentiment_summary(storage.load_all())
    assert empty_summary["total"] == 0

    records = [
        {
            "comment_id": f"id-{i}",
            "author": "Viewer",
            "comment": f"Awesome stream {i}",
            "sentiment": "Positive" if i < 7 else ("Negative" if i < 9 else "Neutral"),
            "confidence": 0.91,
            "probabilities": {"Negative": 0.04, "Neutral": 0.05, "Positive": 0.91},
            "timestamp": "2026-12-12 12:00:00",
            "source": "Simulated Stream",
            "is_simulated": True,
        }
        for i in range(10)
    ]
    storage.insert_records(records)
    df = storage.load_all()
    summary = compute_sentiment_summary(df)
    assert summary["total"] == 10
    assert summary["positive"] == 7
    assert summary["negative"] == 2
    assert summary["neutral"] == 1
    assert summary["positive_pct"] == 70.0

    insights = generate_creator_insights(df)
    assert any("mostly positive" in line.lower() for line in insights)

    storage.clear()
    assert storage.load_all().empty


def test_simulated_comments_and_youtube_error_handling() -> None:
    gen = SimulatedLiveCommentGenerator(seed=42)
    batch = gen.next_batch(count=4)
    assert len(batch) == 4
    assert all(c.is_simulated for c in batch)
    assert all(c.source == "Simulated Stream" for c in batch)

    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")
    with pytest.raises(ValueError):
        extract_video_id("short_id")

    with pytest.raises(YouTubeAPIError):
        YouTubeLiveChatCollector(api_key="")


def test_predictor_missing_model_and_context_tracker(tmp_path: Path) -> None:
    with pytest.raises(ModelNotReadyError):
        SentimentPredictor(tmp_path / "missing_model")

    tracker = StreamContextTracker(window_size=5)
    sample = PredictionResult(
        comment="not bad",
        cleaned_comment="not bad",
        label_id=2,
        sentiment="Positive",
        confidence=0.52,
        probabilities={"Negative": 0.20, "Neutral": 0.28, "Positive": 0.52},
        timestamp="2026-12-12 12:00:00",
    )
    ctx = tracker.observe(sample)
    assert ctx["is_borderline"] is True
    assert ctx["window_dominant_sentiment"] == "Positive"


def test_trained_model_inference_if_present() -> None:
    model_dir = Path(__file__).resolve().parent.parent / "models" / "distilbert_sentiment"
    if not (model_dir / "config.json").exists():
        pytest.skip("Trained DistilBERT model not yet saved locally.")

    predictor = SentimentPredictor(model_dir)
    res_pos = predictor.predict_one("This live coding explanation is super helpful and clear!")
    res_neg = predictor.predict_one("Terrible audio echo and blurry stream, please fix this.")
    assert res_pos.sentiment in {"Positive", "Neutral", "Negative"}
    assert 0.0 <= res_pos.confidence <= 1.0
    assert abs(sum(res_pos.probabilities.values()) - 1.0) < 0.02
    assert res_neg.sentiment in {"Positive", "Neutral", "Negative"}


def test_security_tls_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cert_file = tmp_path / "certs" / "localhost.crt"
    key_file = tmp_path / "certs" / "localhost.key"

    generated_cert, generated_key = ensure_local_tls_certificate(cert_file, key_file)
    assert generated_cert.exists()
    assert generated_key.exists()
    assert verify_tls_pair(generated_cert, generated_key) is True

    # Missing or mismatched paths must fail verification cleanly.
    assert verify_tls_pair(tmp_path / "missing.crt", generated_key) is False

    fake_key = "AIzaSyD-ExampleFakeKey123456789012345"
    leaked = f"GET https://www.googleapis.com/youtube/v3/videos?id=abc&key={fake_key} failed"
    redacted = sanitize_log_message(leaked, secrets=[fake_key])
    assert fake_key not in redacted
    assert "[REDACTED]" in redacted

    monkeypatch.setenv("YOUTUBE_API_KEY", "env_test_key")
    assert load_api_key_securely(None) == "env_test_key"
    assert load_api_key_securely("ui_override_key") == "ui_override_key"


def test_deployment_model_resolution_and_https_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dashboard.app import resolve_model_source
    from run_https import build_https_streamlit_command

    assert is_huggingface_repo_id("username/distilbert-livestream-sentiment") is True
    assert is_huggingface_repo_id(tmp_path / "missing_model") is False
    assert is_huggingface_repo_id("./local_model") is False
    assert is_huggingface_repo_id("models/distilbert_sentiment") is False

    missing_dir = tmp_path / "no_model_here"
    monkeypatch.setenv("SENTIMENT_MODEL_SOURCE", "demo-user/distilbert-sentiment")
    assert resolve_model_source(missing_dir) == "demo-user/distilbert-sentiment"

    present_dir = tmp_path / "local_model"
    present_dir.mkdir()
    (present_dir / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_model_source(present_dir) == str(present_dir)

    cmd = build_https_streamlit_command(port=8502)
    assert "--server.sslCertFile" in cmd
    assert "--server.sslKeyFile" in cmd
    assert "--server.enableXsrfProtection" in cmd
    assert "127.0.0.1" in cmd
    assert "8502" in cmd
