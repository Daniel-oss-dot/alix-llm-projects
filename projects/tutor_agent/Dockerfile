FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY projects ./projects
# Install the locked runtime into a relocatable venv; no local environment is copied.
RUN uv export --frozen --no-dev --no-emit-project --format requirements-txt > requirements.txt \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --require-hashes -r requirements.txt \
    && uv pip install --python /opt/venv/bin/python --no-deps .

FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ALIX_STORAGE_DIR=/app/storage
RUN groupadd --gid 10001 tutor && useradd --uid 10001 --gid tutor --create-home tutor
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=tutor:tutor data/samples/knowledge_corpus ./data/samples/knowledge_corpus
COPY --chown=tutor:tutor scripts ./scripts
# The corpus loader locates data relative to the projects package. Keep both under /app.
COPY --chown=tutor:tutor projects ./projects
RUN mkdir -p /app/storage && chown tutor:tutor /app/storage
USER tutor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)); assert r['redis_connected']"
CMD ["uvicorn", "projects.tutor_agent.api.app:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
