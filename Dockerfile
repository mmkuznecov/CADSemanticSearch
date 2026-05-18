FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System libs needed by deps:
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libgomp1 libgl1 libglib2.0-0 p7zip-full build-essential \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 app

WORKDIR /app

# Install Python deps first, from a minimal package skeleton, so this
# layer caches when only source changes.
COPY pyproject.toml README.md ./
COPY common/__init__.py    common/__init__.py
COPY api/__init__.py       api/__init__.py
COPY dataset/__init__.py   dataset/__init__.py
COPY embedders/__init__.py embedders/__init__.py
COPY indexer/__init__.py   indexer/__init__.py
COPY scripts/__init__.py   scripts/__init__.py
RUN pip install .

# Now the actual source. Edits below only invalidate these layers.
COPY --chown=app:app common/    ./common/
COPY --chown=app:app api/       ./api/
COPY --chown=app:app dataset/   ./dataset/
COPY --chown=app:app embedders/ ./embedders/
COPY --chown=app:app indexer/   ./indexer/
COPY --chown=app:app scripts/   ./scripts/

# /app/data is the bind-mount target — pre-create and chown so the
# non-root app user can write to it.
RUN mkdir -p /app/data && chown -R app:app /app

# Defaults that match api/main.py's getenv() calls.
ENV PROCESSED_DIR=/app/data/processed \
    INDEX_DIR=/app/data/index \
    DB_PATH=/app/data/catalogue.db \
    POINTCLOUDS_DIR=/app/data/processed/pointclouds \
    FEEDBACK_DIR=/app/data/feedback

USER app
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]