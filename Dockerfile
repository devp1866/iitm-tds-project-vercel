FROM python:3.11-slim

WORKDIR /app

# ─── System deps ────────────────────────────────────────────────────────────
# gcc         — required to compile some Python wheels
# libpango-1.0, libgdk-pixbuf2.0, libffi, shared-mime-info — for WeasyPrint
# fonts-liberation — provides Liberation Sans/Serif for PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libgdk-pixbuf2.0-0 \
    libffi-dev \
    shared-mime-info \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# ─── Python deps ────────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── App source ─────────────────────────────────────────────────────────────
COPY . .

# Upload temp directory
RUN mkdir -p /tmp

# ─── Server ─────────────────────────────────────────────────────────────────
EXPOSE 8000

# 2 workers, 300s timeout for ML + LLM tasks, preload reduces per-request cold start
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "300", "--preload", "app:app"]
