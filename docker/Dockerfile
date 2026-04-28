FROM python:3.11-slim

LABEL maintainer="HalluGuard-RAG Team"
LABEL description="HalluGuard-RAG: Hallucination-Resistant QA System"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Environment
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV QDRANT_IN_MEMORY=true
ENV DEVICE=cpu

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/health'); assert r.status_code == 200"

# Default command: start API server
CMD ["python", "run_pipeline.py", "serve"]
