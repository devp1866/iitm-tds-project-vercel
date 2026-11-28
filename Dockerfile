FROM python:3.11-slim

WORKDIR /app

# ─── System deps ────────────────────────────────────────────────────────────
# gcc — compile fallback only if a wheel isn't available on target arch
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# ─── Python deps ────────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── App source (filtered by .dockerignore) ─────────────────────────────────
COPY . .
RUN chmod +x docker-entrypoint.sh \
    && useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /tmp \
    && chown -R appuser:appuser /app

USER appuser

# ─── Server ─────────────────────────────────────────────────────────────────
EXPOSE 8000

# One worker avoids duplicating Polars/Pandas/LangChain memory on small instances;
# request threads and the Redis job queue keep the UI responsive.
CMD ["./docker-entrypoint.sh"]
