# PYTHON-RagMcpServer — Knowledge-Base RAG MCP service
#
# Base: a patched RHEL 9 distribution. Replaces the Debian (bookworm-slim) base
# so the image pulls current, backported gnutls / openssl / zlib / util-linux
# packages — closing the Trivy Critical/High OS-package findings at the source
# (bump the base, not a CVE allowlist).
#   Default: Rocky Linux 9 (free, no entitlement, RHEL-9 compatible).
#   Drop-in alternates (same RHEL-9 package set):
#     almalinux/almalinux:9
#     registry.access.redhat.com/ubi9/ubi9
#   For reproducible builds you may pin a minor, e.g. rockylinux/rockylinux:9.6.
FROM rockylinux/rockylinux:9

# --- Toolchain + trust store (run as root) ---------------------------------
# The Rocky 9 minimal base already ships ca-certificates, tar and curl (as
# curl-minimal). Installing full `curl` conflicts with the base curl-minimal,
# so we only (re)assert ca-certificates/tar and reuse the existing curl.
RUN dnf -y install --setopt=install_weak_deps=False ca-certificates tar \
    && dnf clean all && rm -rf /var/cache/dnf

# Local CA bundle (homelab S3/Qdrant) into the RHEL trust store.
COPY root-ca.pem /usr/share/pki/ca-trust-source/anchors/localca.crt
RUN update-ca-trust extract

# Point every client at the (now local-CA-aware) system bundle — RHEL path.
ENV REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt \
    SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt \
    CERTINFO=/etc/pki/tls/certs/ca-bundle.crt \
    AWS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt

WORKDIR /app

# Non-root user with fixed UID/GID 1000.
RUN groupadd -g 1000 app && useradd -m -s /bin/sh -u 1000 -g 1000 app \
    && mkdir -p /home/app/.cache/uv && chown -R app:app /app /home/app

# uv (static binary) into a shared location. The base's curl-minimal fetches it.
# RHEL 9 ships Python 3.9, so the interpreter is provided hermetically by uv
# (a standalone CPython 3.12) rather than a distro modulestream.
ENV UV_INSTALL_DIR=/usr/local/bin
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && uv --version

USER app

# Install the exact major the project pins (>=3.12,<3.13) from uv's managed set.
RUN uv python install 3.12

# uv build behavior: compile bytecode, native TLS (system CA store), link by copy.
ENV UV_COMPILE_BYTECODE=1 \
    UV_NATIVE_TLS=true \
    UV_LINK_MODE=copy

# Layer 1: dependencies (resolved from pyproject.toml)
COPY pyproject.toml README.md ./
RUN uv sync --no-install-project --no-dev --no-editable

# Layer 2: source code + install project
COPY --chown=app:app . /app
RUN uv sync --no-install-project --no-dev --no-editable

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
