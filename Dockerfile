FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/aravalli-rag HF_HOME=/models/hf FASTEMBED_CACHE_PATH=/models/fastembed
WORKDIR /opt/aravalli-rag
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY pipeline pipeline
COPY frontend frontend
COPY evaluation evaluation
RUN mkdir -p data /models && useradd -m appuser && chown -R appuser:appuser /opt/aravalli-rag /models
USER appuser
