# ICE's own program. The database is the second container (compose.yml); the answering model runs in Ollama, outside.
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /ice
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 PATH=/ice/.venv/bin:$PATH
# the packages first: an update of ICE's code alone does not fetch them again
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY alembic.ini ./
COPY alembic ./alembic
COPY models ./models
COPY data ./data
COPY src ./src
RUN useradd --create-home --uid 1000 ice && mkdir -p /data /home/ice/.cache/huggingface && chown -R ice:ice /data /home/ice
USER ice
ENV PYTHONPATH=/ice ICE_HOST=0.0.0.0
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30m CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["python", "-m", "src.start"]
