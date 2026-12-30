# Quality gates (CLAUDE.md):
#   make check           -- the single quality gate: format + lint + types + tests
#   make test-integration-- Testcontainers tier (Docker required; P6 layer)

UV ?= uv

.PHONY: check lint format test test-integration help

check: lint ## Full quality gate (ruff format check, ruff check, mypy, pytest)
	$(UV) run mypy
	$(UV) run pytest

lint: ## Ruff format check + lint
	$(UV) run ruff format --check .
	$(UV) run ruff check .

test: ## Unit + contract + integration tests (mocked, no Docker)
	$(UV) run pytest

test-integration: ## Docker tier: real dependencies via Testcontainers
	@test -d tests/integration || { echo "Brak katalogu tests/integration -- warstwa Testcontainers jeszcze nie istnieje (P6)."; exit 0; }
	$(UV) run pytest tests/integration

format: ## Format code and auto-fix lint issues
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'
