FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8501

WORKDIR /app

# Create non-root user for secure container execution (UID 1000 matches Hugging Face Spaces)
RUN useradd --create-home --uid 1000 appuser

# Install CPU-only PyTorch wheel first to avoid pulling large CUDA runtime libraries on CPU cloud hosts
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY .streamlit ./.streamlit
COPY src ./src
COPY dashboard ./dashboard
COPY app.py ./
COPY results ./results
COPY models ./models

RUN mkdir -p /app/.cache/huggingface /app/results && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=5)"

CMD ["sh", "-c", "exec streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --server.enableCORS=true --server.enableXsrfProtection=true"]
