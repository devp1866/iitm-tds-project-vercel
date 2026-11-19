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
RUN chmod +x docker-entrypoint.sh

# Upload temp directory
RUN mkdir -p /tmp

# ─── Server ─────────────────────────────────────────────────────────────────
EXPOSE 8000

# One worker avoids duplicating Polars/Pandas/LangChain memory on the small
# free instance; request threads and the job queue still keep the UI responsive.
CMD ["./docker-entrypoint.sh"]
