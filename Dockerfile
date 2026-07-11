# =====================================================================
# MedReport Context Correlator — runtime image (single-stage slim)
#
# Multi-arch friendly: works on x86_64 (CPU one-shot) and gpu-runner hosts
# (use the sglang-gpu / sglang-cpu-fallback sibling services for actual
# model serving — this image only ships the **app** + FastAPI process).
#
# Why not CUDA base image? The app process itself is pure-Python / CPU
# work (FastAPI + pydantic + httpx + retrieval). Only the **sglang**
# sibling services need GPU access, and they ship their own dedicated
# images (see docker-compose.yml).
# =====================================================================
FROM python:3.11-slim AS app

# Avoid pyc / enable unbuffered stdout/stderr (重要 for `docker logs` / `compose logs`).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MCC_CONTAINER_RUNTIME=docker \
    MCC_DISABLE_LIFESPAN_WARMUP=0

# Minimal system deps for cryptography / gmssl / pdfplumber / pydicom wheels.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates curl tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifest first for better layer caching.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy source + project meta.
COPY pyproject.toml /app/pyproject.toml
COPY src/ /app/src/
COPY config.yaml /app/config.yaml

# Pre-create runtime dirs with sane defaults; volumes override at runtime.
RUN mkdir -p /app/data /app/logs /app/models /app/bench/synth/out /app/bench/realistic/out

# Non-root user for the app process (defence in depth).
RUN groupadd -r mcc && useradd -r -g mcc -d /app mcc \
 && chown -R mcc:mcc /app
USER mcc

# Health check hits the FastAPI liveness probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

# tini reaps zombies + forwards signals properly.
ENTRYPOINT ["/usr/bin/tini", "--"]

# Default command: uvicorn the FastAPI app. `docker run --rm` works;
# docker-compose.yml overrides with --workers etc. when needed.
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "mcc.api.main:app", \
     "--host", "0.0.0.0", "--port", "8080", \
     "--log-level", "info", "--proxy-headers", "--forwarded-allow-ips=*"]