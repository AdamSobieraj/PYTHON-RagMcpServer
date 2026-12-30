# PYTHON-RagMcpServer — Knowledge-Base RAG MCP service
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# Install local CA certificates (homelab S3/Qdrant)
COPY root-ca.pem /usr/local/share/ca-certificates/localca.crt
RUN update-ca-certificates

ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    CERTINFO=/etc/ssl/certs/ca-certificates.crt \
    AWS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app

# Non-root user with fixed UID/GID 1000
RUN groupadd -g 1000 app && useradd -m -s /bin/sh -u 1000 -g 1000 app
RUN mkdir -p /home/app/.cache/uv && chown -R app:app /app /home/app

USER app

# uv: use system python, prefer cache, copy from cache (mounted volume)
ENV UV_PYTHON_PREFERENCE=only-system \
    UV_SYSTEM_PYTHON=true \
    UV_COMPILE_BYTECODE=1 \
    UV_NATIVE_TLS=true \
    UV_LINK_MODE=copy

# Layer 1: dependencies (resolved from pyproject.toml)
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --no-install-project --no-dev --no-editable

# Layer 2: source code + install project
COPY --chown=app:app . /app
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --no-install-project --no-dev --no-editable

# Clean bytecode from venv
RUN find /app/.venv -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true \
    && find /app/.venv -type f -name '*.pyc' -delete 2>/dev/null || true \
    && find /app/.venv -type f -name '*.pyo' -delete 2>/dev/null || true

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1

EXPOSE 9000

# Default: streamable-HTTP MCP transport
CMD ["python", "-m", "rag_mcp_server", "--transport", "http", "--host", "0.0.0.0", "--port", "9000"]
