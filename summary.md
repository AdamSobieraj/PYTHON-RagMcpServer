# Funkcjonalności — PYTHON-RagMcpServer

Serwis MCP (FastMCP) eksponujący bazę wiedzy ISO 20022 jako tool'e MCP.
Wydzielony z `PYTHON-Agent-MCP` — niezależny serwis; z resztą świata mówi
wyłącznie przez sieć (Qdrant, S3, model embeddingu, Postgres).

## Serwis MCP (serce projektu)

- Serwis FastMCP — 3 tool'e: `query_knowledge_base` (RAG),
  `get_s3_markdown_document` (pełny dokument z S3),
  `get_s3_markdown_document_range` (zakres bajtowy)
- 3 transporty: stdio (domyślny), SSE, HTTP streamable (`/mcp`)
- Mapowanie błędów domenowych na odpowiedzi MCP (`app/errors.py`)

## RAG / wyszukiwanie

- Strategie: `dense` (wektory) i `hybrid` (wektory + BM25 rzadkie, fuzja RRF);
  wybór przez konfigurację / parametr
- BM25 jako czysta logika domeny (`domain/bm25.py`): tokenize (stop-words
  PL/EN, NFKD), idf/tf, permutacje punktów, indeks trwały per kolekcja
- Cache schematu kolekcji z ponowieniem po awarii; degradacja do dense
  zamiast crashu
- `top_k`, prefetch limit; limit egzekwowany po stronie sklepu
  (bez fetch-all-then-slice)

## Embeddings

- Klient OpenAI-compatible (LM Studio / LocalAI / OpenAI) — httpx,
  batching, retry z backoff + jitter tylko na `TransientError`,
  przekładanie błędów statusów na błędy domeny
- Walidacja odpowiedzi (liczba wektorów, wymiar), szacowanie kosztów
  tokenów (`COST_*`)

## Dokumenty S3/MinIO

- Pobieranie markdownów i zakresów bajtowych
- Walidacja URI `s3://` (scheme, bucket, key), SSRF-guard na hostach,
  opcjonalny CA bundle

## Metryki (zawsze aktywne)

- Dwa backendy za portem `IMetricsRepository`: **Postgres** (psycopg2, pool)
  i **plik JSONL** — wybór przez profil, zero zmian w feature'ach
- Metryki: retrieval (latency, score, strategy), generation, full-RAG
  (łańcuch tury z linkami), chunking E1–E4 (w tym wiersze „manual"),
  koszty E2
- Agregaty (avg / percentyle p50 / p95 / p99), filtry (godziny, kolekcja,
  strategia), `init_metrics_db` (CLI DDL)

## Konfiguracja (2 warstwy)

- **ENV**: `config.py` — jedyny moduł czytający `os.environ`
  (pydantic-settings, `.env`)
- **Profile JSON**: `config/default.json` + `<profil>.json` (deep-merge),
  nadpisy `APP__SEKCJA__KLUCZ`, montowany plik runtime; loader czysty
  i testowany

## Obserwowalność

- structlog **wyłącznie na stderr** (stdout = protokół MCP), JSON/konsola,
  `correlation_id` per tool
- Automatyczne maskowanie PII (e-mail, telefon, IBAN, PESEL/NIP) jako
  procesor — także w śladach wyjątków i argumentach pozycyjnych

## Architektura i jakość

- Ports & adapters (hexagonal) + pionowe feature slice'e;
  composition root `bootstrap.py`; port `Clock` (zero `datetime.now()`
  w logice)
- Brama: `ruff` (format + lint) + `mypy --strict` + `pytest`; pokrywka
  ≥ 90% dla domeny / schematów / observability / config (obecnie 99,8%)
- Piramida testów: unit / kontrakty per port (fake + real) / integracja
  (Testcontainers: Postgres, Qdrant) / e2e (MCP journey po HTTP)
- CI: 5 workflow'ów (ci; security: gitleaks / pip-audit / Semgrep / Trivy;
  integration w Dockerze; e2e; release: GHCR + SBOM + cosign + eksport
  kontraktu `mcp-tools.json`)

## CLI deweloperskie

- `init_metrics_db` — DDL bazy metryk
- `build_bm25_index` — budowa indeksu BM25
- `export_mcp_tools` — eksport kontraktu tooli (`mcp-tools.json`)

## Repo i higiena git

- `.env` — sekrety, **poza gitem** (ignorowane); `.env.example` — szablon do commitu
- `.gitignore` ignoruje: artefakty Pythona, `.venv`, cache'y
  (`.ruff_cache`/`.pytest_cache`/`.mypy_cache`), pokrywkę (`.coverage`, `htmlcov/`),
  dane runtime (`rag_metrics.jsonl`, `*.log`)
- Trzymane lokalnie (ignorowane): `claude-lm.sh` (wewnętrzny IP + token dev)
- `root-ca.pem` — **publiczny** certyfikat CA (nie klucz) → bezpieczny do commitu
- Celowo **w** gicie: `uv.lock`, `.env.example`, `.python-version`, `.gitleaks.toml`,
  `.dockerignore`, `config/`
