# Production Air-Gap Ready Container for Arabic Enterprise RAG OS
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    RAG_HOST=0.0.0.0 \
    RAG_PORT=8080 \
    RAG_CORPUS_DIR=/app/sample_docs \
    RAG_WEB_DIR=/app/web \
    RAG_DATA_DIR=/app/data \
    RAG_AUDIT_LOG_PATH=/app/data/audit.jsonl

WORKDIR /app

# Create non-root enterprise service account
RUN groupadd --system ragos && useradd --system --gid ragos --create-home ragos

COPY pyproject.toml requirements.txt LICENSE README.md ./
COPY src/ ./src/
COPY sample_docs/ ./sample_docs/
COPY web/ ./web/

RUN mkdir -p /app/data && chown -R ragos:ragos /app

USER ragos

EXPOSE 8080

HEALTHCHECK --interval=20s --timeout=5s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=3)" || exit 1

CMD ["python3", "-m", "arabic_rag_os", "serve", "--host", "0.0.0.0", "--port", "8080"]
