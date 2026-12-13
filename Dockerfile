# Multi-stage / optimized slim Python 3.12 image
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

# Set working directory
WORKDIR /app

# Install system dependencies (curl for healthcheck, build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy packaging specifications
COPY pyproject.toml README.md ./

# Copy source code, serialized ML models, and CLI
COPY pyproject.toml README.md ./
COPY models/ ./models/
COPY cli/ ./cli/

# Install python dependencies including ML extras (CPU-only PyTorch to keep image small)
RUN mkdir -p src/autoroute && touch src/autoroute/__init__.py && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir .

# Copy source code
COPY src/ ./src/

# Create logs and data directories
RUN mkdir -p /app/logs /app/data

# Install package in editable mode
RUN pip install --no-cache-dir -e .

# Expose FastAPI Gateway port
EXPOSE 8000

# Healthcheck probe (verified every 15s)
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start uvicorn gateway
CMD ["uvicorn", "autoroute.api.app:app", "--host", "0.0.0.0", "--port", "8000"]