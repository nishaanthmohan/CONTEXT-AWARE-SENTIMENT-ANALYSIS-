# Real-Time Context-Aware Sentiment Analysis and Visualization of Social Media Live-Stream Comments Using Fine-Tuned DistilBERT

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/distilbert-base-uncased)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Deep Learning capstone project that fine-tunes Hugging Face **DistilBERT** (`distilbert-base-uncased`) on a real 3-class Twitter Sentiment dataset (`162,980` raw records → `160,600` cleaned records) and deploys it inside an interactive **Streamlit + Plotly** creator analytics dashboard (**LiveStream Audience Sentiment Analytics**) supporting both **YouTube Live Chat API** and **Simulated Live-Stream** modes, local **HTTPS/TLS**, and cloud deployment.

-------

## 1. Project Introduction

Content creators hosting live streams receive rapid bursts of viewer comments containing slang, emojis, sarcasm cues, and negations (for example, *"Not bad at all!"* vs *"Not worth watching"*). Reading raw chat at scale makes it difficult to tell whether audience mood is improving or turning negative.

This project implements a complete machine learning and analytics pipeline—not just a UI prototype:
- Inspects, cleans, and splits `162,980` labeled social media records into stratified **80% train / 10% validation / 10% test** datasets.
- Fine-tunes `distilbert-base-uncased` with PyTorch (`AdamW`, linear warmup/decay, CUDA AMP) for 3-class classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`).
- Achieves **97.91% Accuracy** and **0.9770 Macro F1-Score** on the held-out `16,060`-sample test set.
- Serves cached real-time predictions with confidence scores and timestamps into a hardened **Streamlit + Plotly** creator dashboard backed by SQLite storage.

-------

## 2. Problem Statement

Traditional rule-based or bag-of-words sentiment tools fail to capture word order and bidirectional context in short, informal live-stream messages—especially negation flipping (*"not good"* vs *"not bad"*). Creators need an accurate, low-latency Transformer-based system that classifies live audience comments into **Positive**, **Negative**, and **Neutral** sentiments and surfaces live trends and actionable insights during a broadcast.

---

## 3. Objectives

1. Collect comments from a live stream (via YouTube Data API v3 or an offline simulated stream module).
2. Preprocess incoming comments while preserving punctuation, emojis, and negation cues.
3. Fine-tune `distilbert-base-uncased` for 3-class sentiment classification (`0`, `1`, `2`).
4. Evaluate generalization strictly on a held-out 10% stratified test split.
5. Cache the trained model once and classify live incoming comments with confidence scores and timestamps.
6. Persist stream results in SQLite and visualize live counts, distributions, trends, and data-grounded creator insights in Streamlit + Plotly.

---

## 4. Proposed Methodology

1. **Dataset Inspection & Cleaning (`src/preprocess.py`)**: Inspect column names, missing values, duplicates, and label distributions; drop invalid/empty rows; deduplicate exact `(text, label)` pairs; map `-1.0 / 0.0 / 1.0` to `0 / 1 / 2` (`Negative / Neutral / Positive`) without inventing synthetic labels; split 80/10/10 with stratification.
2. **Model Fine-Tuning (`src/train.py`)**: Load `distilbert-base-uncased` tokenizer and `AutoModelForSequenceClassification(num_labels=3)`, tokenize with `max_length=128` and dynamic padding, fine-tune with `AdamW` (`lr=2e-5`, `batch_size=16`, linear warmup/decay, mixed precision on CUDA), and save the best checkpoint by validation Macro F1.
3. **Evaluation (`src/evaluate.py`)**: Evaluate on `test.csv` and save real Accuracy, Macro Precision/Recall/F1, `classification_report.txt`, and `confusion_matrix.png`.
4. **Live Ingestion & Inference (`src/live_comments.py`, `src/youtube_live.py`, `src/predict.py`, `src/storage.py`)**: Keep YouTube Live Chat API polling separate from simulated comment generation; run batch inference with `SentimentPredictor` (supporting local weights or Hugging Face Hub model IDs) and store results in SQLite.
5. **Creator Dashboard (`dashboard/app.py`)**: Render KPI cards, live comment feed, donut chart, bar chart, time-bucketed trend lines, data-driven creator insights, and stream controls.

---

## 5. Architecture and Workflow

### Project Architecture Diagram

```mermaid
flowchart LR
    subgraph DataAndTraining["Offline Training & Evaluation Pipeline"]
        RAW["Twitter_Data.csv (162,980 rows)"] --> PREP["src/preprocess.py (Clean & 80/10/10 Split)"]
        PREP --> TRAIN["src/train.py (Fine-Tune DistilBERT)"]
        TRAIN --> MODEL["models/distilbert_sentiment/"]
        PREP --> EVAL["src/evaluate.py"]
        MODEL --> EVAL
        EVAL --> RES["results/ (Metrics & Confusion Matrix)"]
    end

    subgraph RealtimeApp["Real-Time LiveStream Analytics App"]
        SIM["src/live_comments.py (Simulated Stream)"] --> STREAM["Incoming Comment Queue"]
        YT["src/youtube_live.py (YouTube Live API)"] --> STREAM
        STREAM --> PRED["src/predict.py (Cached DistilBERT Inference)"]
        MODEL --> PRED
        PRED --> DB["src/storage.py (SQLite + Aggregation)"]
        DB --> UI["dashboard/app.py (Streamlit + Plotly)"]
    end
```

### End-to-End Workflow Diagram

```mermaid
flowchart TD
    A["Receive Incoming Comment"] --> B["Validate & Normalize Whitespace (Preserve Negation/Emojis)"]
    B --> C["Tokenize with DistilBERT Tokenizer (max_length=128)"]
    C --> D["Forward Pass on Fine-Tuned DistilBERT"]
    D --> E["Softmax Probabilities -> Label (Neg/Neu/Pos) + Confidence"]
    E --> F["Attach Timestamp & Optional Rolling Stream Context Note"]
    F --> G["Persist to SQLite (results/live_comments.db)"]
    G --> H["Update Metrics, Donut, Bar, Trend Chart, Feed & Creator Insights"]
```

---

## 6. Dataset Details

- **Source File**: `dataset/Twitter_Data.csv`
- **Raw Shape**: `162,980` rows × `2` columns (`clean_text`, `category`)
- **Missing Values**: `4` missing `clean_text`, `7` missing `category` (`11` rows dropped)
- **Empty / Whitespace Texts Removed**: `1`
- **Duplicate `(text, label)` Rows Removed**: `2,368` (prevents train/val/test leakage)
- **Conflicting Duplicate Texts Removed**: `0`
- **Cleaned Shape**: `160,600` rows × `3` columns (`text`, `label`, `sentiment`)
- **Label Mapping**:
  - `-1.0` → `0` (`Negative`): `35,082`
  - `0.0` → `1` (`Neutral`): `54,195`
  - `1.0` → `2` (`Positive`): `71,323`
- **Stratified Splits**:
  - Training (`80%`): `128,480` (`Negative: 28,066`, `Neutral: 43,356`, `Positive: 57,058`)
  - Validation (`10%`): `16,060` (`Negative: 3,508`, `Neutral: 5,419`, `Positive: 7,133`)
  - Testing (`10%`): `16,060` (`Negative: 3,508`, `Neutral: 5,420`, `Positive: 7,132`)

---

## 7. DistilBERT & Context-Awareness Explanation

**DistilBERT** (`distilbert-base-uncased`) is a distilled 6-layer bidirectional Transformer encoder trained via knowledge distillation from BERT-base (768 hidden size, 12 attention heads, `gelu` activation, 30,522-token vocabulary).

### How Context-Awareness Works Here
- **Within-Comment Bidirectional Attention**: Every token attends to all tokens on both its left and right. This allows DistilBERT to model negation (*"not bad at all"* vs *"not good"*), intensifiers (*"actually super clear"*), and informal social media phrasing inside a single comment.
- **Preserved Preprocessing**: Unlike traditional bag-of-words pipelines that strip punctuation or stopwords like `"not"` and `"no"`, `preprocess_comment_for_inference()` only normalizes whitespace/newlines so contextual cues remain intact.
- **Scope Limitation & Optional Stream Context Tracker**: DistilBERT classifies **each comment independently**—it does not read multi-user conversation threads. A separate `StreamContextTracker` in `src/predict.py` tracks the rolling mood across the last 12 comments and flags borderline predictions (`confidence < 55%`) without altering DistilBERT's own output probabilities.

---

## 8. Training Procedure

Configured in `src/train.py`:
- **Base Checkpoint**: `distilbert-base-uncased` (discarding masked-LM head and training a fresh 3-class `DistilBertForSequenceClassification` head + encoder end-to-end)
- **Classification Head**: `3` labels (`0: Negative`, `1: Neutral`, `2: Positive`)
- **Tokenizer**: Truncation with `max_length=128` + dynamic batch padding (`DataCollatorWithPadding`)
- **Optimizer & Schedule**: `AdamW` (`lr=2e-5`, `weight_decay=0.01`), linear warmup (10% of total steps) + linear decay, gradient clipping (`max_norm=1.0`)
- **Mixed Precision**: Automatic Mixed Precision (`torch.amp`) enabled automatically when CUDA GPU is present; falls back cleanly to CPU.
- **Model Selection**: Best checkpoint saved to `models/distilbert_sentiment/` based on validation Macro F1-score.

---

## 9. Model Evaluation (Held-Out Test Results)

Trained for `2` epochs on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`1276.76s` / ~21.3 min) and evaluated via `python -m src.evaluate` on `16,060` unseen test samples (`results/evaluation_metrics.json`):

| Metric | Score |
| --- | --- |
| **Test Accuracy** | **97.91%** (`0.97914`) |
| **Macro Precision** | **97.75%** (`0.97754`) |
| **Macro Recall** | **97.65%** (`0.97651`) |
| **Macro F1-Score** | **97.70%** (`0.97701`) |

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **Negative** (`0`) | 0.9641 | 0.9632 | 0.9636 | 3,508 |
| **Neutral** (`1`) | 0.9907 | 0.9799 | 0.9853 | 5,420 |
| **Positive** (`2`) | 0.9779 | 0.9864 | 0.9821 | 7,132 |

![DistilBERT Sentiment Test Confusion Matrix](results/confusion_matrix.png)

---

## 10. Real-Time Data Collection

- **Simulated Stream (`src/live_comments.py`)**: Offline generator producing varied positive, negative, and neutral live-stream comments (including negation, emojis, and Q&A messages) clearly tagged `is_simulated=True` and surfaced with a prominent **Simulated Mode** notice in the UI.
- **YouTube Live Chat API (`src/youtube_live.py`)**: Separate `YouTubeLiveChatCollector` using `google-api-python-client` (`youtube.videos().list` → `activeLiveChatId` → `youtube.liveChatMessages().list` with `nextPageToken` deduplication) with automatic API-key redaction on error messages.

---

## 11. Dashboard Features

Title: **LiveStream Audience Sentiment Analytics** (`dashboard/app.py` / `app.py`)
- **A. Overview Metrics**: Total, Positive, Negative, Neutral counts and Overall Positive Sentiment %.
- **B. Live Comment Feed**: Color-coded, HTML-escaped cards (Green = Positive, Red = Negative, Blue = Neutral) with confidence %, author, timestamp, and source badge (`SIMULATED` or `YOUTUBE LIVE`).
- **C. Sentiment Distribution**: Interactive Plotly donut chart.
- **D. Sentiment Trend Analysis**: Interactive Plotly multi-line chart bucketed in 10-second intervals.
- **E. Sentiment Bar Chart**: Interactive Plotly bar chart of total sentiment counts.
- **F. Creator Insights**: Factual summaries strictly derived from observed counts and recent-window deltas.
- **G. Controls**: Start/Stop Stream, Pause/Resume Dashboard Updates, Refresh Now, Clear Comments, Data Source selector, Simulated Scenario selector, and a custom single-comment test form.

---

## 12. Project Folder Structure & File Guide

```text
sentiment-analysis-capstone/
├── .github/workflows/ci.yml          # GitHub Actions syntax & pytest CI workflow
├── .streamlit/
│   ├── config.toml                   # Hardened cloud-safe Streamlit defaults
│   └── secrets.toml.example          # Template for local/cloud secrets
├── dataset/
│   ├── .gitkeep
│   ├── README.md                     # Instructions for placing Twitter_Data.csv (gitignored)
│   └── processed/                    # Stratified train.csv, val.csv, test.csv (gitignored)
├── models/
│   └── distilbert_sentiment/         # Saved fine-tuned model & tokenizer (gitignored)
├── src/
│   ├── __init__.py                   # Package marker
│   ├── preprocess.py                 # Dataset inspection, cleaning, label mapping, 80/10/10 split
│   ├── train.py                      # DistilBERT fine-tuning script (GPU/CPU)
│   ├── evaluate.py                   # Test-set metrics, classification report, confusion matrix
│   ├── predict.py                    # Cached SentimentPredictor (local or HF Hub) & StreamContextTracker
│   ├── live_comments.py              # Simulated live-stream comment generator
│   ├── youtube_live.py               # YouTube Data API v3 live chat collector
│   ├── storage.py                    # SQLite persistence, metric aggregation, creator insights
│   ├── security.py                   # Local X.509 TLS certificate generator & secret redaction
│   └── publish_model.py              # Upload saved model weights to Hugging Face Hub
├── dashboard/
│   └── app.py                        # Streamlit + Plotly creator analytics dashboard
├── notebooks/
│   ├── colab_train.py                # Standalone Google Colab training & evaluation script
│   └── colab_train_distilbert.ipynb  # Ready-to-run Google Colab GPU notebook
├── results/                          # Inspection JSON, training history, evaluation metrics, confusion matrix
├── tests/
│   ├── conftest.py                   # Pytest path setup
│   └── test_pipeline.py              # Automated test suite (9 tests)
├── app.py                            # Root entrypoint shim for Streamlit Cloud / HF Spaces
├── run_https.py                      # Hardened local HTTPS launcher (https://localhost:8501)
├── run_https.ps1                     # PowerShell wrapper for local HTTPS launch
├── Dockerfile                        # Production container image (CPU PyTorch + non-root user)
├── .dockerignore
├── .env.example
├── .gitattributes
├── .gitignore
├── requirements.txt                  # Full local development & training dependencies
├── requirements-deploy.txt           # Slimmer deployment dependencies
├── DEPLOY.md                         # Cloud & Docker deployment guide
├── LICENSE                           # MIT License
└── README.md
```

---

## 13. Installation Instructions

```bash
git clone <your-repo-url>
cd sentiment-analysis-capstone
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Install PyTorch (CUDA 12.4 for NVIDIA GPU, or standard CPU wheel):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 14. How to Run the Project

```bash
# 0. Place Twitter_Data.csv in dataset/ (see dataset/README.md)

# 1. Inspect, clean, and split the dataset (80/10/10)
python -m src.preprocess

# 2. Fine-tune DistilBERT (saved to models/distilbert_sentiment/)
python -m src.train --epochs 2 --batch-size 16 --lr 2e-5

# 3. Evaluate on the held-out 10% test set
python -m src.evaluate

# 4. Run automated tests
pytest -v

# 5. Launch the Streamlit dashboard locally over HTTPS (https://localhost:8501)
python run_https.py
# Or using PowerShell:
# .\run_https.ps1
```

### Security & Local HTTPS Environment
- **Local TLS (`certs/localhost.crt`, `certs/localhost.key`)**: Auto-generated via `python -m src.security` (2048-bit RSA + X.509 v3 SAN for `localhost`, `127.0.0.1`, `::1`).
- **Hardened Configuration**: `.streamlit/config.toml` keeps cloud-safe defaults (`enableCORS = true`, `enableXsrfProtection = true`, `gatherUsageStats = false`, `showErrorDetails = "none"`, `toolbarMode = "minimal"`), while `run_https.py` binds strictly to `127.0.0.1` and applies `--server.sslCertFile` / `--server.sslKeyFile` for local HTTPS.
- **Input & Secret Hygiene**: Live feed comments, authors, metric cards, and insights are HTML-escaped (`html.escape`); YouTube API keys are masked in UI inputs and redacted from error logs; `.env`, `.streamlit/secrets.toml`, and `certs/` are excluded via `.gitignore`.
- **Cloud Deployment**: Ready for **Hugging Face Spaces**, **Streamlit Community Cloud**, and **Docker / Cloud Run / Render**—see [DEPLOY.md](DEPLOY.md).

### Google Colab Training Option (No Local GPU)
1. Open [notebooks/colab_train_distilbert.ipynb](notebooks/colab_train_distilbert.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**) — or run `python notebooks/colab_train.py`.
2. Upload `dataset/Twitter_Data.csv` (or pre-split `train.csv`, `val.csv`, `test.csv`).
3. Download `distilbert_capstone_artifacts.zip` and extract into your local project root to populate `models/distilbert_sentiment/` and `results/`.

---

## 15. YouTube Live API Configuration

1. Create a project in Google Cloud Console and enable **YouTube Data API v3**.
2. Create an **API Key** under *APIs & Services → Credentials*.
3. Set it as an environment variable, add it to `.streamlit/secrets.toml` (copied from `.streamlit/secrets.toml.example`), or paste it into the dashboard sidebar:
   ```powershell
   $env:YOUTUBE_API_KEY="YOUR_API_KEY_HERE"
   ```
4. Select **YouTube Live API** in the dashboard sidebar, enter an active live stream URL or 11-character Video ID, and click **Start Stream**.

------

## 16. Limitations and Future Enhancements

- **Domain Shift**: The classifier is trained on Twitter political/social text (`Twitter_Data.csv`), so gaming/tech livestream jargon or heavy emoji-only spam may have lower confidence than standard English sentences.
- **Comment-Level Context**: Each comment is scored independently; multi-turn sarcasm referencing an earlier viewer's message or video visuals is not modeled.
- **Languages**: `distilbert-base-uncased` is English-centric; multilingual or code-mixed (e.g., Hinglish) chat can benefit from fine-tuning `xlm-roberta-base` or `distilbert-base-multilingual-cased`.
- **Future Work**: Add Twitch/Kick IRC connectors, per-topic keyword clustering for negative spikes, and continual fine-tuning on creator-labeled stream chat logs.
