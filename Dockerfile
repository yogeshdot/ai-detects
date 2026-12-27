FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WANDB_MODE=offline

WORKDIR /app

# Install system dependencies required by scientific wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for hardened prototype runtime
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install numpy pandas scipy scikit-learn xgboost joblib \
    fastapi uvicorn pydantic gradio matplotlib pytest httpx mlflow wandb

COPY --chown=appuser:appuser . .

# Ensure writable data/artifacts directories exist and train artifacts on build
RUN mkdir -p data/raw data/processed data/policy_corpus data/tableau \
    artifacts/models artifacts/reports artifacts/tracking/runs \
    artifacts/tracking/mlruns artifacts/tracking/wandb docs && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
