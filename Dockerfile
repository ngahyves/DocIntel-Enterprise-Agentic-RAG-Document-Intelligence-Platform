# ═══════════════════════════════════════════════════════════════════
#  Stage 1 — BUILDER : compile wheels (psycopg, onnxruntime, etc.)
# ═══════════════════════════════════════════════════════════════════
FROM python:3.11-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build toolchain — needed only here, not in runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /build/wheels \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt


# ═══════════════════════════════════════════════════════════════════
#  Stage 2 — MODELS : download HF models once, cache them
# ═══════════════════════════════════════════════════════════════════
FROM python:3.11-slim AS models

WORKDIR /models

# Minimal deps to run SentenceTransformer download
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        sentence-transformers==3.3.1

# HF_HOME is where sentence-transformers caches weights
ENV HF_HOME=/models/hf_cache

RUN python - <<'EOF'
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('BAAI/bge-small-en-v1.5')
CrossEncoder('BAAI/bge-reranker-base')
EOF

# ═══════════════════════════════════════════════════════════════════
#  Stage 3 — RUNTIME : minimal, no build tools, no torch CUDA
# ═══════════════════════════════════════════════════════════════════
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

# Runtime-only system libs (libgomp for onnxruntime/OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install pre-built wheels — no compilation, fast layer
COPY --from=builder /build/wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Baked HF models (BGE embedder + BGE reranker)
COPY --from=models /models/hf_cache /app/hf_cache

# Application code + local ONNX classifier
COPY app/ ./app/
COPY src/ ./src/
COPY mcp_server/ ./mcp_server/
COPY configs/ ./configs/
COPY models/classifier/ ./models/classifier/

# Create user, writable dirs, and chown — all BEFORE switching to non-root
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/uploads /app/logs \
    && chown -R appuser:appuser /app

USER appuser

# Import check: pass a dummy DATABASE_URL so module-level validation doesn't fail.
# No real connection is made — create_engine() is lazy.
RUN DATABASE_URL=postgresql://dummy:dummy@localhost:5432/dummy \
    python -c "from app.main import app; print('import check OK')"

# Port for Hugging Face Spaces
EXPOSE 7860

# Healthcheck without curl (uses stdlib urllib)
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]