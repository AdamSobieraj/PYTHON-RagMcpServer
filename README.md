# PYTHON-RagMcpServer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**MCP service (retrieval)** — exposes the ISO 20022 knowledge base as MCP tools:
vector search in Qdrant (`query_knowledge_base`) and fetching source documents from
S3/MinIO (`get_s3_markdown_document`, `get_s3_markdown_document_range`).

> Carved out of `PYTHON-Agent-MCP` (the donor). A standalone service — it depends on no
> other project in `RAG-projects/`; it talks to the rest of the world only over the
> network (Qdrant, S3, the embedding model, Postgres).

## Entry point

| Transport | Command |
|---|---|
| HTTP (streamable) | `python -m rag_mcp_server --transport http --port 9000 --host 0.0.0.0` |
| SSE | `python -m rag_mcp_server --transport sse --port 9000` |
| STDIO | `python -m rag_mcp_server` (default) |

HTTP endpoint: `http://<host>:9000/mcp`.

## Structure
```
rag_mcp_server/
├── main.py                # entry point (python -m rag_mcp_server)
├── bootstrap.py           # composition root: adapters (embeddings, Qdrant, S3) + metrics
├── config.py              # ENV layer (pydantic-settings — the only module that reads os.environ)
├── config_loader.py       # profiled JSON config (pure logic)
├── app/                   # FastMCP definition + tools (server.py), error mapping (errors.py)
├── features/
│   ├── rag/               # service.py — RAG (dense/hybrid), top_k, strategy
│   ├── documents/         # service.py — fetching documents from S3
│   └── metrics/           # service.py — per-RAG-turn metrics collector
├── domain/                # pure logic: bm25.py, metrics.py, s3.py, errors.py, retrieval.py, points.py
├── ports/                 # protocols: embeddings, vector_store, clock, documents, metrics, retrieval
├── adapters/
│   ├── http/              # embeddings.py — embedding client (httpx, batch, retry, costs)
│   ├── qdrant/            # store.py — ingest; query.py — search (dense/hybrid, RRF);
│   │                      # sparse.py — building BM25 sparse vectors over a collection (post-ingest)
│   ├── s3/                # documents.py — S3/MinIO access (documents)
│   ├── db/                # metrics_postgres.py (metrics DB DDL: POSTGRES_SCHEMA constant)
│   ├── file/              # metrics_jsonl.py — JSONL metrics storage
│   └── clock/             # system.py — system clock
├── schemas/               # data models: config.py (profile schema), metrics.py, embeddings.py
├── shared/                # cost_usage.py, retry.py (backoff), url_guard.py (SSRF),
│   │                      # metrics_mapping.py (mapping DB rows → metrics DTOs)
├── observability/         # masking.py — PII masking (pure logic);
│   │                      # logging.py — structlog → stderr (bridge to stdlib logging)
└── scripts/               # developer CLI: init_metrics_db.py, build_bm25_index.py,
    │                      # export_mcp_tools.py (export the mcp-tools.json contract — release)
config/                    # default.json, dev.json (one level ABOVE the package!)
```
> `config_loader.py` looks for `config/` **one level up** from the package — that is why
> `config/` sits at the project root, while `config_loader.py` lives directly in the package.
> BM25 index CLI: `python -m rag_mcp_server.scripts.build_bm25_index <collection>`.

## Configuration

Two complementary layers:

1. **Environment** — DSNs, keys, client parameters. Read exclusively in
   `config.py` (pydantic-settings, `.env` loaded there); documented in `.env.example`.
   Secret values live only in ENV / the secret store, never in profile files.
2. **JSON profiles** — non-secret, per-environment values. `config/default.json`
   (every key) + `config/<profile>.json` (only the differences, deep-merge).
   Profile selection: `APP_PROFILE` (default `default`). ENV override:
   `APP__SECTION__KEY` (e.g. `APP__RETRIEVAL__DEFAULT_TOP_K=50`);
   highest priority: the mounted runtime file (`APP_CONFIG_PATH`).

| Variables / keys | Purpose |
|---|---|
| `QDRANT_API`, `QDRANT_API_KEY` | vector database |
| `EMBEDDING_*` | embedding model (base_url/model/dim/batch…) |
| `S3_*`, `S3_CA_BUNDLE` | S3/MinIO (documents) |
| `METRICS_DB_*` | metrics — Postgres (`metrics.storage="postgres"`) |
| `APP__METRICS__STORAGE`, `APP__METRICS__FILE_PATH` | metrics — `file`/`postgres` backend, JSONL path |
| `COST_*` | cost accounting (tokens) |
| `APP__RETRIEVAL__DEFAULT_TOP_K` | default number of chunks |
| `APP__LOGGING__LEVEL`, `APP__LOGGING__JSON_OUTPUT` | log level and format |

Full list: `.env.example`.

## Logging

- All logs go **only to stderr** — in stdio transport the MCP protocol flows over
  stdout, so writing to stdout would break the connection.
- `structlog` bridged onto stdlib `logging`: one chain of processors for both our own
  code and third-party libraries (httpx, boto3, qdrant_client, …).
- **PII masking is automatic** (`observability/masking.py` as a structlog processor):
  e-mail, phone, IBAN, PESEL (national ID), NIP (tax ID) are masked before they reach
  the sink — including in exception traces and in `positional_args`
  (e.g. `logger.info("Contact: %s", email)` → `Contact: j***@example.com`).
- Correlation: every invoked tool gets a `correlation_id` (contextvars), which lands in
  every log line produced by that operation.
- Configuration: the profile `logging` section — `logging.level`
  (`debug|info|warning|error`) and `logging.json_output`
  (`true` = JSON lines in production, `false` = console in dev).

## Local run
```bash
cp .env.example .env            # fill in the values
uv sync                         # install dependencies (creates .venv)
python -m rag_mcp_server --transport http --port 9000
```

> You can use any free port (e.g. `--port 8000`, as used in local testing); just keep
> the endpoint (`http://<host>:<port>/mcp`) and the Inspector **Server URL** consistent
> with the port you actually start on.

## Docker
```bash
docker build -t python-rag-mcp-server .
docker run --env-file .env -p 9000:9000 python-rag-mcp-server
```

## Testing with the MCP Inspector

A manual, browser-based way to exercise the MCP server over streamable-HTTP without
writing a client.

1. Start the server (HTTP transport) — bind to `0.0.0.0` so it is reachable from outside:
   ```bash
   uv run python -m rag_mcp_server --transport http --port 9000 --host 0.0.0.0
   ```
2. Run the Inspector in Docker (official image):
   ```bash
   docker run --rm -p 6274:6274 \
     --add-host=host.docker.internal:host-gateway \
     ghcr.io/modelcontextprotocol/inspector:2.10.0
   ```
3. Open <http://localhost:6274> in your browser.
4. Set **Transport** = **Streamable HTTP** and **Server URL** =
   `http://host.docker.internal:9000/mcp`
   (or the host's LAN IP, e.g. `http://192.168.50.114:9000/mcp`, if that is how you
   reach the server).
5. Click **Connect** — it should list the 3 tools
   (`query_knowledge_base`, `get_s3_markdown_document`,
   `get_s3_markdown_document_range`).
6. Call `query_knowledge_base` (e.g. query `co to iso20022`, collection
   `iso20022_business`) and inspect the returned chunks.

> Note: `--add-host=host.docker.internal:host-gateway` lets the Inspector container
> reach a service running on the Docker **host** (from inside a container, `localhost`
> is the container itself, not the host).

## Tests and quality gate
```bash
uv sync --all-extras
uv run task check          # ruff format + ruff check + mypy (strict) + pytest
uv run task test           # pytest only
uv run task test-integration
```
A single gate (`task check`) passes **without network and without Docker** — everything
the tests need is either pure logic or a fake plugged into the composition root.

### Test layout (pyramid)
```
tests/
├── fakes/          # shared port fakes (Clock, Embeddings, RetrievalEngine,
│                   #   IMetricsRepository, S3DocumentService) — the only place
├── contracts/      # CONTRACT SUITES per port, run over EVERY implementation
│                   #   (e.g. IMetricsRepository: fake + JSONL file [+ Postgres in Docker])
├── unit/           # pure logic: domain, schemas, config loader,
│                   #   adapters with fake transports (httpx.MockTransport)
├── integration/    # feature flows through the REAL composition (bootstrap.set_*),
│                   #   MCP tools via `call_tool`; Docker tier:
│                   #   test_metrics_repository_postgres.py, test_qdrant_engine.py
└── containers.py   # PINNED image tags (postgres, qdrant) + docker_available()
```
Rules:
- Tests swap providers **in the composition root** (`bootstrap.set_*`,
  `metrics_collector.attach`) — never by monkeypatching globals.
- `tests/conftest.py` pins the metrics repository to a temp file — no test creates
  `rag_metrics.jsonl` in the working directory.
- **The Docker tier (Testcontainers)** runs only when the Docker daemon is available
  (`tests/containers.py::docker_available()`); otherwise the tests are skipped and the
  gate stays green. pytest markers: `docker`, `live`
  (live = real third-party calls — never in CI).

### CI pipeline (GitHub Actions)

One workflow per concern (`.github/workflows/`):

| Workflow | Trigger | Contents |
|---|---|---|
| `ci.yml` | every PR + push to `main` | `uv lock --check`, ruff (format + lint), mypy (strict), tests (no `live`), build smoke — `sonarqube` additionally, **only if** the repo has `SONAR_HOST_URL` + `SONAR_TOKEN` |
| `security.yml` | every PR + weekly | gitleaks (pinned ruleset `.gitleaks.toml`), `pip-audit`, Semgrep (SARIF; triage in review, not hard-fail), Trivy filesystem (fail on HIGH/CRITICAL) |
| `integration.yml` | PRs touching adapters/ports/tests | Docker tier (Testcontainers: Postgres, Qdrant) + post-test leftover-container check (ryuk) |
| `e2e.yml` | every PR | image build → Trivy (image) → start in Docker → MCP journeys over streamable-HTTP (`tests/e2e/mcp_journey_client.py`): initialize → tools/list → tools/call with response envelope |
| `release.yml` | tag `v*` | gate (mirrors `ci`) → build → Trivy **before** push → GHCR (`:v…`, `:<SHA>`, `:latest`) → export `mcp-tools.json` (data contract — the OpenAPI equivalent for MCP) → SBOM (syft, CycloneDX + sha256) → cosign (keyless) → GitHub Release with notes and artifacts |

Common rules: dependencies installed with `uv sync --frozen` (dev extras only where
there are tests/lints); images built once and promoted as the same artifact
(per-environment rebuilds forbidden); secrets only from GitHub secrets — none in
workflow files.

## License

Open source under the **MIT License** — a permissive license: you may use, modify,
merge, publish, distribute, sublicense and sell the code (including commercially),
with attribution and without warranty or liability on the authors. The full text
lives in [`LICENSE`](LICENSE).

Copyright (c) 2026 Adam Sobieraj
