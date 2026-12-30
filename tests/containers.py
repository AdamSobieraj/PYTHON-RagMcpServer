"""Container image tags + Docker availability probe (single source of truth).

CLAUDE.md: image versions are pinned in one place per dependency — never as
ad-hoc strings scattered across tests. The Docker tier
(``tests/integration/test_metrics_repository_postgres.py``,
``tests/integration/test_qdrant_engine.py``) is skipped when Docker is not
available, so the quality gate stays green on hosts without a daemon.
"""

from __future__ import annotations

import shutil
import subprocess

# Pinned image tags (bump here only; Renovate/Dependabot-friendly single place).
POSTGRES_IMAGE = "postgres:16-alpine"
QDRANT_IMAGE = "qdrant/qdrant:v1.21.0"

_docker_checked = False
_docker_available = False


def _docker_info_ok() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def docker_available() -> bool:
    """True when a Docker daemon is reachable from this host (checked once)."""
    global _docker_checked, _docker_available
    if not _docker_checked:
        _docker_available = shutil.which("docker") is not None and _docker_info_ok()
        _docker_checked = True
    return _docker_available
