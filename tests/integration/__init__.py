"""Integration tier: feature flows with the real composition (bootstrap).

Mocked-only by default (fast, no Docker): external boundaries (retrieval
engine, embedder, S3) are overridden at the composition root with the shared
fakes, never by monkeypatching module globals. The Testcontainers tier lives
in ``tests/containers.py``-backed suites and is skipped when Docker is absent.
"""
