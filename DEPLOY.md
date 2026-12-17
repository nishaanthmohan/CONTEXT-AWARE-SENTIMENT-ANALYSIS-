# Deployment Guide — LiveStream Audience Sentiment Analytics

This project includes a trained **255 MB DistilBERT** checkpoint (`models/distilbert_sentiment/model.safetensors`). Because GitHub rejects individual files over **100 MB** without Git LFS, choose the deployment path that best fits your workflow.

---

## Option 1 (Recommended): Hugging Face Spaces (Free 16 GB RAM, Auto HTTPS)

Hugging Face Spaces gives you **16 GB RAM** on the free CPU tier (plenty for PyTorch + DistilBERT) and handles HTTPS automatically.

### A. Deploy Using Docker SDK (Self-Contained)
1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) with **SDK = Docker** (`CPU basic · 16 GB`).
2. Add this YAML header at the top of `README.md` in the Space repo so Spaces routes traffic to port `8501`:
   ```yaml
   ---
   title: LiveStream Audience Sentiment Analytics
   sdk: docker
   app_port: 8501
   ---
   ```
3. Push your project files (excluding `dataset/`, `certs/`, `.env`, `.venv/`). To include `models/distilbert_sentiment/model.safetensors` in the Space repo:
   ```bash
   git lfs install
   git lfs track "*.safetensors"
   ```
   *(Or omit `models/` weights and set `SENTIMENT_MODEL_SOURCE` as a Space Variable — see Option 2 Step 1.)*
4. *(Optional)* Add `YOUTUBE_API_KEY` under **Space Settings → Variables and secrets → New secret**.
5. Spaces builds `Dockerfile` automatically and serves your app at `https://<your-space>.hf.space`.

### B. Deploy Using Streamlit SDK on Hugging Face Spaces
1. Create a Space with **SDK = Streamlit** (`app_file: app.py` or default `app.py`).
2. Upload `app.py`, `dashboard/`, `src/`, `results/`, `.streamlit/config.toml`, `requirements-deploy.txt` (rename or copy to `requirements.txt` for Spaces, or keep `requirements.txt`), and either upload `models/distilbert_sentiment/` via Git LFS or set `SENTIMENT_MODEL_SOURCE` in Space Variables.

---

## Option 2: Streamlit Community Cloud (GitHub + Hugging Face Model Hub)

Streamlit Community Cloud deploys directly from a standard GitHub repository (without needing Git LFS for the 255 MB weights):

1. **Upload the trained model to Hugging Face Hub** (one time, from your project folder):
   ```powershell
   $env:HF_TOKEN="YOUR_HUGGINGFACE_WRITE_TOKEN"
   python -m src.publish_model --repo-id your-username/distilbert-livestream-sentiment
   ```
2. **Push your code to GitHub** (`.gitignore` already skips `models/*`, `certs/`, `.env`, `.streamlit/secrets.toml`, and `dataset/processed/`).
3. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**:
   - **Repository:** `<your-github-repo>`
   - **Main file path:** `app.py` (or `dashboard/app.py`)
4. Under **Advanced settings → Secrets**, paste:
   ```toml
   SENTIMENT_MODEL_SOURCE = "your-username/distilbert-livestream-sentiment"
   # Optional for real YouTube Live Chat mode:
   # YOUTUBE_API_KEY = "YOUR_YOUTUBE_DATA_API_V3_KEY"
   ```
5. Click **Deploy**. Streamlit Community Cloud serves your app automatically over HTTPS.

> **Note on Memory:** If Streamlit Community Cloud's free container hits memory limits while installing CUDA-enabled PyTorch, copy `requirements-deploy.txt` into `requirements.txt` and prepend `--extra-index-url https://download.pytorch.org/whl/cpu` plus `torch>=2.2.0` so only the slim CPU wheel is installed.

---

## Option 3: Docker Container (Render, Railway, Google Cloud Run, or Local Docker)

A production `Dockerfile` (non-root `appuser`, CPU-only PyTorch wheel, XSRF/CORS enabled, `/_stcore/health` check, `$PORT`-aware) is already included.

### Build & Run Locally with Docker
```powershell
cd sentiment-analysis-capstone
docker build -t livestream-sentiment .
docker run --rm -p 8501:8501 -e YOUTUBE_API_KEY="YOUR_KEY_IF_NEEDED" livestream-sentiment
```
Then open `http://localhost:8501` (or put behind a TLS reverse proxy like Caddy/Nginx in production).

### Cloud Container Hosts (Render / Railway / Google Cloud Run)
- **Google Cloud Run:**
  ```bash
  gcloud run deploy livestream-sentiment \
    --source . \
    --platform managed \
    --region us-central1 \
    --memory 2Gi \
    --cpu 2 \
    --allow-unauthenticated
  ```
  Cloud Run automatically sets `PORT=8080` and terminates HTTPS in front of the container. Set `SENTIMENT_MODEL_SOURCE` if your container build does not include `models/distilbert_sentiment/`.
- **Render / Railway:** Connect your GitHub repo, select **Docker** runtime, allocate at least **2 GB RAM**, and set `SENTIMENT_MODEL_SOURCE` (and optionally `YOUTUBE_API_KEY`, `SENTIMENT_DB_PATH=/tmp/live_comments.db`).

---

## Option 4: Local HTTPS Presentation Mode (Your Laptop)

For local college demonstrations over HTTPS:
```powershell
cd sentiment-analysis-capstone
python run_https.py
```
Open **`https://localhost:8501`** in Chrome or Edge (accept the self-signed certificate warning on first visit, or trust `certs/localhost.crt` once with `certutil -user -addstore Root certs\localhost.crt`).
