"""Adapter: OpenAI-compatible embeddings server (httpx).

Target servers: local embeddings (LM Studio, LocalAI, Ollama), bypassing
the strict validations of the official OpenAI SDK.

CLAUDE.md boundary rules applied here:

- all configuration is passed explicitly by the caller (the composition
  layer reads it from the validated settings -- this adapter never reads
  the environment itself);
- the response from outside the process is validated against
  ``schemas.embeddings.EmbeddingResponse`` before use;
- vendor exceptions (httpx, malformed JSON) are translated into domain
  errors at this boundary;
- retries key off ``TransientError`` only (``shared.retry``);
- the endpoint URL passes the SSRF scheme allow-list (``shared.url_guard``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import httpx
import structlog
from pydantic import ValidationError as PydanticValidationError

from rag_mcp_server.adapters.clock.system import SystemClock
from rag_mcp_server.domain.errors import (
    ConflictError,
    DomainError,
    NotFoundError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)
from rag_mcp_server.ports.clock import Clock
from rag_mcp_server.ports.embeddings import Embeddings
from rag_mcp_server.schemas.embeddings import EmbeddingResponse
from rag_mcp_server.shared.retry import retry_on_transient
from rag_mcp_server.shared.url_guard import validate_outbound_url

logger = structlog.get_logger()


def _domain_error_for_status(status_code: int, body_excerpt: str) -> DomainError:
    """Map a non-2xx embeddings HTTP status to a domain error."""
    detail = f"HTTP {status_code}" + (f": {body_excerpt}" if body_excerpt else "")
    if status_code in (401, 403):
        return UnauthorizedError(f"Access to the embedding server was denied. {detail}")
    if status_code == 404:
        return NotFoundError(f"The embedding endpoint does not exist. {detail}")
    if status_code == 409:
        return ConflictError(detail)
    if status_code in (408, 425, 429) or status_code >= 500:
        return TransientError(detail)
    return ValidationError(detail)


class LocalEmbeddingClient(Embeddings):
    """Embedding client for local servers.

    Sends raw HTTP requests (httpx), handling specific JSON formatting
    errors (HTTP 400 on a raw string input) of local servers.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 16,
        max_retries: int = 3,
        base_delay: float = 1.0,
        timeout: float = 600.0,
        append_eos: bool = False,
        eos_token: str = "",
        ssl_verify: bool = False,
        trust_env: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Clock | None = None,
    ) -> None:
        if not base_url:
            raise ValidationError("No embedding server URL: provide base_url or set EMBEDDING_BASE_URL")
        if dimensions is None:
            raise ValidationError("No embedding dimensionality: provide dimensions or set EMBEDDING_DIM")

        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions

        # Retry mechanism configuration (exponential backoff + jitter,
        # keyed off TransientError in shared.retry).
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep

        # Read timeout (seconds) for one embedding HTTP request.
        # Local models (e.g. 4B on LM Studio) can need minutes per batch.
        self.timeout = timeout

        # Limit on the number of texts sent in a single HTTP request.
        self.batch_size = batch_size

        # EOS token workaround. Some local embedding models (e.g. Qwen3-Embedding
        # via llama.cpp) use last-token pooling and were trained with an EOS/SEP at
        # the end of the text. When the GGUF header does not declare
        # add_eos_token=true, llama.cpp computes the vector from the last word
        # instead of the EOS state (lower retrieval quality) and warns about it.
        # Instead of patching the GGUF we append the model's EOS token to every
        # text on the client side. Enable with append_eos; the token string is
        # supplied via eos_token (both from the validated settings).
        self.append_eos = append_eos
        self.eos_token = eos_token

        # Cost timestamps come from the Clock port (never wall-clock datetime.now()).
        self._clock: Clock = clock or SystemClock()

        # SSRF guard: only http/https endpoints may leave the process.
        self.endpoint_url = validate_outbound_url(base_url)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Persistent HTTP client (connection pooling). ``trust_env=None``
        # keeps the httpx default (honour proxy/CA environment).
        self._client = httpx.Client(
            headers=headers,
            verify=ssl_verify,
            trust_env=True if trust_env is None else trust_env,
            transport=transport,
        )

        # Cost counters (E2 metrics): number of successful HTTP calls
        # and number of texts sent for embedding.
        self.http_requests = 0
        self.texts_embedded = 0

        logger.info(
            "Initialized LocalEmbeddingClient",
            model=self.model,
            endpoint=self.endpoint_url,
            append_eos=bool(self.append_eos and self.eos_token),
        )

    def close(self) -> None:
        """Release the underlying HTTP client (composition-root shutdown)."""
        self._client.close()

    def reset_counters(self) -> None:
        """Reset cost counters (call between documents / experiments)."""
        self.http_requests = 0
        self.texts_embedded = 0

    def _clean_text(self, text: object) -> str:
        """Private method for cleaning a single text."""
        page_content = getattr(text, "page_content", None)
        if page_content is not None:
            text = page_content

        clean = str(text).replace("\n", " ").strip()
        # Guard against an empty string within a batch
        return clean if clean else " "

    def _append_eos(self, text: str) -> str:
        """Append the configured EOS token when append_eos is enabled.

        The token is appended directly (no separator): EOS is a boundary
        token, so it must stand alone at the very end of the text. Empty
        placeholders are left untouched.
        """
        if self.append_eos and self.eos_token and text.strip():
            return f"{text}{self.eos_token}"
        return text

    # ------------------------------------------------------------------
    # HTTP boundary: one attempt, domain errors out
    # ------------------------------------------------------------------

    def _post_once(self, payload: dict[str, object]) -> list[list[float]]:
        """Single HTTP attempt.

        Raises:
            TransientError: network failure, 408/429/5xx, or a 400 whose
                payload shape was just corrected (str -> list) for a retry.
            UnauthorizedError / NotFoundError / ConflictError / ValidationError:
                permanent failures -- never retried.
        """
        try:
            response = self._client.post(self.endpoint_url, json=payload, timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise TransientError(f"Connection problem with the embedding server: {exc}") from exc

        if 200 <= response.status_code < 300:
            return self._parse_success(response, payload)

        # Local servers (LM Studio/LocalAI) may reject a raw string input;
        # send a single-element list on the next attempt instead.
        if response.status_code == 400 and isinstance(payload.get("input"), str):
            payload["input"] = [payload["input"]]
            raise TransientError("HTTP 400 -- the server expects a list of texts; retrying with a list.")

        raise _domain_error_for_status(response.status_code, response.text[:300])

    def _post_with_retry(self, payload: dict[str, object]) -> list[list[float]]:
        """Main engine: retry (backoff + jitter) on TransientError only."""
        return retry_on_transient(
            lambda: self._post_once(payload),
            max_attempts=max(1, self.max_retries),
            base_delay=self.base_delay,
            sleep=self._sleep,
        )

    # ------------------------------------------------------------------
    # Response validation + cost hook
    # ------------------------------------------------------------------

    def _parse_success(self, response: httpx.Response, payload: dict[str, object]) -> list[list[float]]:
        self.http_requests += 1

        try:
            raw: object = response.json()
        except ValueError as exc:  # JSONDecodeError is a ValueError subclass
            raise ValidationError(f"The embedding server response is not valid JSON: {exc}") from exc

        try:
            body = EmbeddingResponse.model_validate(raw)
        except PydanticValidationError as exc:
            raise ValidationError(f"Invalid format of the embedding server response: {exc}") from exc

        if not body.data:
            raise ValidationError("The embedding server response contains no vectors ('data' is empty).")

        # The response must cover ALL input texts and every vector must have
        # the expected dimension - otherwise the caller would silently work
        # with a partial or wrong-sized result (Qdrant upsert / cosine break).
        input_value = payload.get("input")
        expected_count = len(input_value) if isinstance(input_value, list) else 1
        if len(body.data) != expected_count:
            raise ValidationError(
                f"The number of returned vectors ({len(body.data)}) "
                f"does not match the number of sent texts ({expected_count})."
            )
        for item in body.data:
            if len(item.embedding) != self.dimensions:
                raise ValidationError(
                    f"The dimension of the returned vector ({len(item.embedding)}) "
                    f"does not match the expected dimension ({self.dimensions})."
                )

        self._log_cost(body, payload)

        # The OpenAI API orders results in the 'data' array -- re-sort by
        # index before returning so batch order always matches input order.
        ordered = sorted(body.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]

    def _log_cost(self, body: EmbeddingResponse, payload: dict[str, object]) -> None:
        """Cost usage hook (E2 metrics).

        The OpenAI-compatible embeddings API reports prompt (input) tokens
        in "usage"; when the server reports nothing (e.g. local LM Studio),
        the tokens are estimated from the payload texts.
        """
        try:
            from rag_mcp_server.shared.cost_usage import estimate_tokens, log_cost_usage

            reported = int(body.usage.prompt_tokens) if body.usage and body.usage.prompt_tokens else 0
            if reported > 0:
                input_tokens = reported
                estimated = False
            else:
                raw_input = payload.get("input", "")
                texts = raw_input if isinstance(raw_input, list) else [raw_input]
                input_tokens = sum(estimate_tokens(str(t)) for t in texts)
                estimated = True
            if input_tokens > 0:
                log_cost_usage(
                    model=self.model or "unknown",
                    section="embedding",
                    now=self._clock.now(),
                    input_tokens=input_tokens,
                    output_tokens=0,
                    provider="local",
                    estimated=estimated,
                )
        except Exception as cost_err:
            logger.warning("Cost usage (embedding)", error=str(cost_err))

    # ------------------------------------------------------------------
    # Port contract
    # ------------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts using BATCHING."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        clean_texts = [self._append_eos(self._clean_text(t)) for t in texts]

        # Split the large list of texts into smaller packs (chunks) according
        # to self.batch_size.
        for i in range(0, len(clean_texts), self.batch_size):
            batch = clean_texts[i : i + self.batch_size]
            payload: dict[str, object] = {"input": batch, "model": self.model}

            logger.debug("Sending an embedding batch", batch_no=i // self.batch_size + 1, texts=len(batch))
            batch_embeddings = self._post_with_retry(payload)
            self.texts_embedded += len(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        clean_text = self._clean_text(text)

        # Guard against empty text (returns all zeros for a fast response)
        if clean_text == " ":
            return [0.0] * self.dimensions

        clean_text = self._append_eos(clean_text)
        payload: dict[str, object] = {
            "input": [clean_text],  # We usually send it as a single-element array
            "model": self.model,
        }

        embeddings = self._post_with_retry(payload)
        self.texts_embedded += 1
        return embeddings[0] if embeddings else [0.0] * self.dimensions
