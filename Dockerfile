FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models \
    TORCH_HOME=/home/user/.cache/torch

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face user
RUN useradd -m -u 1000 user

WORKDIR /app

# Python dependencies
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Application files
COPY --chown=user:user . /app

RUN chown user:user /app

USER user

# Download Vosk and PaddleOCR models
RUN python scripts/download_models.py

# Verify defect detection model
RUN test "$(stat -c%s models/pruning/pruned_model_40.pth)" -gt 100000000

# Hugging Face Spaces port
EXPOSE 7860

# Start FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]