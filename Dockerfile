FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY server.py .

RUN python - <<EOF
from sentence_transformers import SentenceTransformer
SentenceTransformer("intfloat/multilingual-e5-base")
EOF

RUN useradd -m appuser
USER appuser

EXPOSE 3333

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:3333/health || exit 1

CMD ["python", "server.py"]
