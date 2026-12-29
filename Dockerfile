# Base image for Python 3.11 with slim Bookworm distribution
FROM python:3.11-slim-bookworm
# Set environment variables for Python and cache directories
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models \
    TORCH_HOME=/home/user/.cache/torch

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for running the application
RUN useradd -m -u 1000 user

# Set working directory for the application
WORKDIR /app

# Copy and install Python dependencies
COPY requirements.txt .
# Upgrade pip and install dependencies from requirements.txt
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application files and set ownership for the non-root user
COPY --chown=user:user . /app
# Ensure the non-root user has ownership of the application directory
RUN chown user:user /app
# Switch to the non-root user for running the application
USER user

# Download required models using the provided script
RUN python scripts/download_models.py

# Verify that the defect detection model has been downloaded correctly
RUN test "$(stat -c%s models/pruning/pruned_model_40.pth)" -gt 100000000

# Expose the port for the FastAPI application
EXPOSE 7860

# Start the FastAPI application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]