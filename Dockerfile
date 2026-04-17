# Multi-stage build for production image
# Stage 1: Builder
FROM pytorch/pytorch:2.0.1-cuda11.7-runtime-ubuntu22.04 as builder

WORKDIR /build

# Install dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Create wheels for all dependencies
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /build/wheels -r requirements.txt


# Stage 2: Runtime
FROM pytorch/pytorch:2.0.1-cuda11.7-runtime-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy wheels from builder
COPY --from=builder /build/wheels /app/wheels

# Install Python packages from wheels
COPY requirements.txt .
RUN pip install --no-cache /app/wheels/* && rm -rf /app/wheels

# Copy application code
COPY config.py .
COPY data/ ./data/
COPY models/ ./models/
COPY training/ ./training/
COPY inference/ ./inference/

# Create directories for data and weights
RUN mkdir -p /app/data/datasets /app/weights /app/logs

# Expose API port
EXPOSE 8000

# Default command: Start API
CMD ["python", "-m", "uvicorn", "inference.api:create_app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
