"""Streamlit Dashboard: LiveStream Audience Sentiment Analytics."""

from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live_comments import SimulatedLiveCommentGenerator
from src.predict import ModelNotReadyError, SentimentPredictor, StreamContextTracker
from src.security import load_api_key_securely
from src.storage import (
    SentimentStorage,
    compute_sentiment_summary,
    generate_creator_insights,
)
from src.youtube_live import YouTubeAPIError, YouTubeLiveChatCollector

MODEL_DIR = PROJECT_ROOT / "models" / "distilbert_sentiment"
DB_PATH = Path(os.getenv("SENTIMENT_DB_PATH", str(PROJECT_ROOT / "results" / "live_comments.db")))
RESULTS_DIR = PROJECT_ROOT / "results"


def resolve_model_source(default_dir: Path = MODEL_DIR, st_secrets: Any = None) -> str:
    """Resolve local model directory first, or fall back to SENTIMENT_MODEL_SOURCE (e.g. HF Hub ID)."""
    if (default_dir / "config.json").exists():
        return str(default_dir)

    for env_name in ("SENTIMENT_MODEL_SOURCE", "HF_MODEL_REPO"):
        env_val = os.getenv(env_name, "").strip()
        if env_val:
            return env_val

    if st_secrets is not None:
        try:
            for key in ("SENTIMENT_MODEL_SOURCE", "HF_MODEL_REPO"):
                secret_val = st_secrets.get(key, "")
                if isinstance(secret_val, str) and secret_val.strip():
                    return secret_val.strip()
        except Exception:
            pass

    return str(default_dir)

SENTIMENT_COLORS = {
    "Positive": "#10B981",
    "Negative": "#EF4444",
    "Neutral": "#3B82F6",
}

st.set_page_config(
    page_title="LiveStream Audience Sentiment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1F2937 100%);
    border: 1px solid #374151;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    color: #F9FAFB;
}
.metric-label {
    font-size: 0.82rem;
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.2;
}
.metric-sub {
    font-size: 0.78rem;
    color: #D1D5DB;
    margin-top: 0.25rem;
}
.comment-card {
    background-color: #111827;
    border: 1px solid #2D3748;
    border-left: 5px solid #3B82F6;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    color: #F3F4F6;
}
.comment-card.Positive { border-left-color: #10B981; }
.comment-card.Negative { border-left-color: #EF4444; }
.comment-card.Neutral { border-left-color: #3B82F6; }
.badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #FFFFFF;
}
.badge.Positive { background-color: #059669; }
.badge.Negative { background-color: #DC2626; }
.badge.Neutral { background-color: #2563EB; }
.insight-box {
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-left: 4px solid #38BDF8;
    border-radius: 8px;
    padding: 0.7rem 0.95rem;
    margin-bottom: 0.5rem;
    color: #E2E8F0;
    font-size: 0.93rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading fine-tuned DistilBERT model...")
def load_predictor(model_path: str) -> SentimentPredictor:
    """Load the fine-tuned DistilBERT model once and reuse across reruns."""
    return SentimentPredictor(model_path)


@st.cache_resource
def get_storage(db_path: str) -> SentimentStorage:
    """Initialize SQLite storage handle."""
    return SentimentStorage(db_path)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "stream_running": False,
        "updates_paused": False,
        "data_source": "Simulated Stream",
        "sim_generator": SimulatedLiveCommentGenerator(),
        "context_tracker": StreamContextTracker(window_size=12),
        "yt_collector": None,
        "yt_connected_video": "",
        "last_context_note": "",
        "stream_error": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def process_and_store_comments(
    predictor: SentimentPredictor,
    storage: SentimentStorage,
    comments: list[Any],
) -> None:
    """Predict sentiment for incoming comments and store them in SQLite."""
    valid_comments = []
    texts = []
    for c in comments:
        txt = (c.text or "").strip()
        if txt:
            valid_comments.append(c)
            texts.append(txt)

    if not valid_comments:
        return

    predictions = predictor.predict_batch(texts)
    records: list[dict[str, Any]] = []
    tracker: StreamContextTracker = st.session_state["context_tracker"]

    for live_c, pred in zip(valid_comments, predictions):
        ctx = tracker.observe(pred)
        st.session_state["last_context_note"] = ctx["context_note"]
        records.append(
            {
                "comment_id": live_c.comment_id,
                "author": live_c.author,
                "comment": pred.cleaned_comment,
                "sentiment": pred.sentiment,
                "confidence": pred.confidence,
                "probabilities": pred.probabilities,
                "timestamp": live_c.timestamp,
                "source": live_c.source,
                "is_simulated": live_c.is_simulated,
            }
        )
    storage.insert_records(records)


def render_metric_card(label: str, value: str, sub: str, accent: str = "#F9FAFB") -> None:
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(sub))
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{safe_label}</div>
            <div class="metric-value" style="color:{accent};">{safe_value}</div>
            <div class="metric-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_distribution_chart(summary: dict[str, Any]) -> None:
    labels = ["Positive", "Negative", "Neutral"]
    values = [summary["positive"], summary["negative"], summary["neutral"]]
    if sum(values) == 0:
        st.info("No comments yet to display sentiment distribution.")
        return

    fig = px.pie(
        names=labels,
        values=values,
        hole=0.52,
        color=labels,
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        margin=dict(t=20, b=20, l=10, r=10),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_bar_chart(summary: dict[str, Any]) -> None:
    labels = ["Positive", "Negative", "Neutral"]
    values = [summary["positive"], summary["negative"], summary["neutral"]]
    fig = px.bar(
        x=labels,
        y=values,
        color=labels,
        text=values,
        color_discrete_map=SENTIMENT_COLORS,
        labels={"x": "Sentiment", "y": "Comment Count"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        margin=dict(t=25, b=20, l=10, r=10),
        height=340,
        yaxis=dict(rangemode="tozero"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_trend_chart(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No comments yet to plot sentiment trends over time.")
        return

    trend_df = df.copy()
    trend_df["dt"] = pd.to_datetime(trend_df["timestamp"], errors="coerce")
    trend_df = trend_df.dropna(subset=["dt"]).sort_values("dt")

    if trend_df.empty:
        st.info("Waiting for valid timestamps to render trend chart.")
        return

    # Bucket comments into 10-second windows so live demo streams show clear multi-point trends.
    trend_df["bucket"] = trend_df["dt"].dt.floor("10s")
    grouped = (
        trend_df.groupby(["bucket", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Positive", "Negative", "Neutral"], fill_value=0)
        .reset_index()
    )

    fig = go.Figure()
    for sentiment in ["Positive", "Negative", "Neutral"]:
        fig.add_trace(
            go.Scatter(
                x=grouped["bucket"],
                y=grouped[sentiment],
                mode="lines+markers",
                name=sentiment,
                line=dict(color=SENTIMENT_COLORS[sentiment], width=2.5),
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        xaxis_title="Time (10s intervals)",
        yaxis_title="Comments per Interval",
        hovermode="x unified",
        margin=dict(t=20, b=20, l=10, r=10),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_live_feed(df: pd.DataFrame, max_items: int = 30) -> None:
    if df.empty:
        st.info("Live comment feed is empty. Click **Start Stream** in the sidebar to begin.")
        return

    recent = df.tail(max_items).iloc[::-1]
    for _, row in recent.iterrows():
        raw_sentiment = str(row["sentiment"])
        sentiment = raw_sentiment if raw_sentiment in SENTIMENT_COLORS else "Neutral"
        conf_pct = float(row["confidence"]) * 100.0
        tag = "SIMULATED" if int(row.get("is_simulated", 1)) == 1 else "YOUTUBE LIVE"
        author = html.escape(str(row.get("author", "Viewer")))
        timestamp = html.escape(str(row["timestamp"]))
        comment_text = html.escape(str(row["comment"]))

        st.markdown(
            f"""
            <div class="comment-card {sentiment}">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                    <div>
                        <strong>{author}</strong>
                        <span style="font-size:0.75rem; color:#9CA3AF; margin-left:0.5rem;">{timestamp}</span>
                        <span style="font-size:0.70rem; color:#FBBF24; margin-left:0.5rem;">[{tag}]</span>
                    </div>
                    <div>
                        <span class="badge {sentiment}">{sentiment} • {conf_pct:.1f}%</span>
                    </div>
                </div>
                <div style="font-size:0.95rem; line-height:1.4;">{comment_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_evaluation_tab() -> None:
    st.subheader("Dataset, Training & Held-Out Test Evaluation")
    inspect_path = RESULTS_DIR / "dataset_inspection.json"
    history_path = RESULTS_DIR / "training_history.json"
    metrics_path = RESULTS_DIR / "evaluation_metrics.json"
    report_path = RESULTS_DIR / "classification_report.txt"
    cm_path = RESULTS_DIR / "confusion_matrix.png"

    if inspect_path.exists():
        data_meta = json.loads(inspect_path.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows", f"{data_meta['raw_shape'][0]:,}")
        c2.metric("Cleaned Rows", f"{data_meta['cleaned_shape'][0]:,}")
        c3.metric("Train / Val / Test", "80/10/10%")
        c4.metric("Test Samples", f"{data_meta['split_sizes']['test']:,}")
    else:
        st.warning("Run `python -m src.preprocess` to generate dataset inspection metrics.")

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.markdown("#### Test Set Performance (Fine-Tuned DistilBERT)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        m2.metric("Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%")
        m3.metric("Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%")
        m4.metric("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%")

        col_left, col_right = st.columns([1, 1])
        with col_left:
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion Matrix (Test Set)")
        with col_right:
            if report_path.exists():
                st.markdown("**Classification Report**")
                st.code(report_path.read_text(encoding="utf-8"), language="text")
    else:
        st.info("Run `python -m src.evaluate` after training to view real test evaluation metrics.")

    if history_path.exists():
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        st.markdown("#### Training History")
        st.dataframe(pd.DataFrame(hist.get("history", [])), use_container_width=True)


def main() -> None:
    init_session_state()
    storage = get_storage(str(DB_PATH))

    st.title("LiveStream Audience Sentiment Analytics")
    st.caption(
        "Real-time context-aware comment classification powered by fine-tuned DistilBERT (`distilbert-base-uncased`)"
    )

    try:
        model_source = resolve_model_source(MODEL_DIR, st_secrets=st.secrets)
        predictor = load_predictor(model_source)
        model_device = str(predictor.device).upper()
    except ModelNotReadyError as exc:
        st.error(f"Model not ready: {exc}")
        st.info(
            "Train and save the model first with:\n"
            "`python -m src.preprocess`\n"
            "`python -m src.train`\n\n"
            "Or for cloud deployment, set `SENTIMENT_MODEL_SOURCE` to your Hugging Face model repo ID."
        )
        render_evaluation_tab()
        return

    with st.sidebar:
        st.header("Stream Controls")
        st.success(f"DistilBERT loaded ({model_device})")

        tls_cert = st.get_option("server.sslCertFile")
        tls_key = st.get_option("server.sslKeyFile")
        bind_addr = st.get_option("server.address") or "default"
        xsrf_on = bool(st.get_option("server.enableXsrfProtection"))
        if tls_cert and tls_key:
            st.info(f"🔒 HTTPS/TLS Active • Bound: {bind_addr} • XSRF: {'ON' if xsrf_on else 'OFF'}")
        else:
            st.info(f"🛡️ Security: CORS ON • XSRF {'ON' if xsrf_on else 'OFF'}")

        data_source = st.radio(
            "Select Data Source",
            options=["Simulated Stream", "YouTube Live API"],
            index=0 if st.session_state["data_source"] == "Simulated Stream" else 1,
        )
        st.session_state["data_source"] = data_source

        yt_api_key = ""
        yt_video_input = ""
        mood_bias = None
        batch_size = 2
        refresh_interval = 2.0

        if data_source == "Simulated Stream":
            mood_option = st.selectbox(
                "Simulated Stream Scenario",
                options=["Balanced Auto", "Positive Wave", "Negative Spike", "Neutral Q&A"],
            )
            mood_map = {
                "Balanced Auto": None,
                "Positive Wave": "Positive",
                "Negative Spike": "Negative",
                "Neutral Q&A": "Neutral",
            }
            mood_bias = mood_map[mood_option]
            batch_size = st.slider("Comments per update", min_value=1, max_value=5, value=2)
            refresh_interval = st.slider(
                "Update interval (seconds)", min_value=1.0, max_value=5.0, value=2.0, step=0.5
            )
        else:
            yt_api_key = st.text_input(
                "YouTube Data API v3 Key",
                type="password",
                help="Or set the YOUTUBE_API_KEY environment variable.",
            )
            yt_video_input = st.text_input(
                "Live Video ID or URL",
                placeholder="e.g. https://www.youtube.com/watch?v=...",
            )
            refresh_interval = st.slider(
                "Poll interval (seconds)", min_value=2.0, max_value=10.0, value=4.0, step=0.5
            )

        btn_c1, btn_c2 = st.columns(2)
        if btn_c1.button("Start Stream", type="primary", use_container_width=True):
            st.session_state["stream_error"] = ""
            if data_source == "YouTube Live API":
                try:
                    resolved_key = load_api_key_securely(yt_api_key, st_secrets=st.secrets)
                    collector = YouTubeLiveChatCollector(api_key=resolved_key or None)
                    collector.connect(yt_video_input)
                    st.session_state["yt_collector"] = collector
                    st.session_state["yt_connected_video"] = yt_video_input
                    st.session_state["stream_running"] = True
                except (YouTubeAPIError, ValueError) as exc:
                    st.session_state["stream_running"] = False
                    st.session_state["stream_error"] = str(exc)
            else:
                st.session_state["stream_running"] = True

        if btn_c2.button("Stop Stream", use_container_width=True):
            st.session_state["stream_running"] = False

        st.session_state["updates_paused"] = st.toggle(
            "Pause Dashboard Updates",
            value=st.session_state["updates_paused"],
        )

        act_c1, act_c2 = st.columns(2)
        refresh_clicked = act_c1.button("Refresh Now", use_container_width=True)
        if act_c2.button("Clear Comments", use_container_width=True):
            storage.clear()
            st.session_state["context_tracker"].reset()
            st.session_state["last_context_note"] = ""
            st.rerun()

        st.divider()
        st.markdown("**Context-Awareness Scope**")
        st.caption(
            "DistilBERT predicts sentiment at the individual comment level using bidirectional "
            "self-attention (handling negation, slang, and emojis within a comment). "
            "Rolling stream mood below is tracked separately as stream-level metadata."
        )

    if st.session_state["stream_error"]:
        st.error(st.session_state["stream_error"])

    if data_source == "Simulated Stream":
        st.warning(
            "Simulated Live-Stream Mode Active: Displayed comments are artificially generated "
            "for real-time demonstration, while sentiment predictions come from the fine-tuned DistilBERT model."
        )

    # Fetch new comments when stream is running and dashboard updates are not paused.
    should_fetch = (st.session_state["stream_running"] and not st.session_state["updates_paused"]) or refresh_clicked
    if should_fetch and st.session_state["stream_running"]:
        if data_source == "Simulated Stream":
            incoming = st.session_state["sim_generator"].next_batch(
                count=batch_size, mood_bias=mood_bias
            )
            process_and_store_comments(predictor, storage, incoming)
        elif st.session_state["yt_collector"] is not None:
            try:
                incoming, _ = st.session_state["yt_collector"].fetch_new_comments()
                process_and_store_comments(predictor, storage, incoming)
            except YouTubeAPIError as exc:
                st.session_state["stream_running"] = False
                st.error(f"YouTube Live polling stopped: {exc}")

    tab_live, tab_eval = st.tabs(["Live Analytics Dashboard", "Model & Dataset Evaluation"])

    with tab_live:
        df = storage.load_all()
        summary = compute_sentiment_summary(df)

        # A. Overview Metrics
        st.subheader("A. Overview Metrics")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_metric_card("Total Comments", f"{summary['total']:,}", "Collected in current session")
        with m2:
            render_metric_card(
                "Positive Comments",
                f"{summary['positive']:,}",
                f"{summary['positive_pct']:.1f}% of stream",
                accent="#10B981",
            )
        with m3:
            render_metric_card(
                "Negative Comments",
                f"{summary['negative']:,}",
                f"{summary['negative_pct']:.1f}% of stream",
                accent="#EF4444",
            )
        with m4:
            render_metric_card(
                "Neutral Comments",
                f"{summary['neutral']:,}",
                f"{summary['neutral_pct']:.1f}% of stream",
                accent="#3B82F6",
            )
        with m5:
            render_metric_card(
                "Overall Positive %",
                f"{summary['positive_pct']:.1f}%",
                "Positive share of total",
                accent="#10B981" if summary["positive_pct"] >= 50.0 else "#FBBF24",
            )

        st.write("")

        # Manual Context-Awareness Probe
        with st.expander("Test a Custom Comment (DistilBERT Context-Awareness Check)", expanded=False):
            with st.form("manual_comment_form", clear_on_submit=True):
                c_in, c_btn = st.columns([5, 1])
                manual_text = c_in.text_input(
                    "Enter a comment (try negation, emojis, or informal phrasing):",
                    placeholder="e.g. Not bad at all, this demo is actually super helpful!",
                )
                submitted = c_btn.form_submit_button("Classify")
            if submitted:
                if not manual_text.strip():
                    st.warning("Please enter a non-empty comment.")
                else:
                    pred = predictor.predict_one(manual_text)
                    st.success(
                        f"Prediction: **{pred.sentiment}** (Confidence: {pred.confidence * 100:.1f}%) | "
                        f"Neg={pred.probabilities['Negative']:.3f}, "
                        f"Neu={pred.probabilities['Neutral']:.3f}, "
                        f"Pos={pred.probabilities['Positive']:.3f}"
                    )

        # C. Sentiment Distribution + E. Sentiment Bar Chart
        col_dist, col_bar = st.columns(2)
        with col_dist:
            st.subheader("C. Sentiment Distribution")
            render_distribution_chart(summary)
        with col_bar:
            st.subheader("E. Sentiment Bar Chart")
            render_bar_chart(summary)

        # D. Sentiment Trend Analysis
        st.subheader("D. Sentiment Trend Analysis")
        render_trend_chart(df)

        # B. Live Comment Feed + F. Creator Insights
        col_feed, col_insights = st.columns([1.45, 1.0])
        with col_feed:
            st.subheader("B. Live Comment Feed")
            render_live_feed(df)
        with col_insights:
            st.subheader("F. Creator Insights")
            for insight in generate_creator_insights(df):
                st.markdown(f'<div class="insight-box">{html.escape(insight)}</div>', unsafe_allow_html=True)

            if st.session_state["last_context_note"]:
                st.markdown("##### Rolling Stream Context (Optional Metadata)")
                st.info(st.session_state["last_context_note"])

    with tab_eval:
        render_evaluation_tab()

    if st.session_state["stream_running"] and not st.session_state["updates_paused"]:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
