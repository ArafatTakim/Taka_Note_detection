# ---------------------------------------------------------------------------
# Bangladeshi Taka Note Detection API - Dockerfile
# ---------------------------------------------------------------------------
FROM python:3.11-slim

# Prevent Python from writing .pyc files & enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System dependencies required by opencv/ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model weights
COPY app.py .
COPY weights/ ./weights/

# Configuration (override at `docker run` with -e if needed)
ENV MODEL_WEIGHTS_PATH=weights/best.pt \
    CONF_THRESHOLD=0.25

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
