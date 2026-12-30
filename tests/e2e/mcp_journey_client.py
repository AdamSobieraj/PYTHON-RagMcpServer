"""E2E MCP journey client (CLAUDE.md: critical journeys against the built app).

Drives the Docker-built image over streamable-HTTP MCP (JSON-RPC over POST):
  1. initialize handshake
  2. tools/list exposes the three knowledge-base tools
  3. tools/call query_knowledge_base returns a structured content envelope
  4. tools/call get_s3_markdown_document returns a structured content envelope

The CI image has no seeded Qdrant/S3, so steps 3-4 assert the *envelope*
(success text or the documented error text) — the service must be up, route
the call and fail gracefully, never with a 5xx or an empty response.

Usage (after building/starting the image, port 9000 mapped to 9100):
    uv run python tests/e2e/mcp_journey_client.py --base-url http://127.0.0.1:9100
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import httpx

EXPECTED_TOOLS = (
    "query_knowledge_base",
    "get_s3_markdown_document",
    "get_s3_markdown_document_range",
)

PROTOCOL_VERSION = "2025-06-18"


class E2EFailure(Exception):
    """A journey step did not meet its expectation."""


class McpHttpSession:
    """Minimal streamable-HTTP MCP client (JSON-RPC over POST, SSE-aware)."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self._endpoint = base_url.rstrip("/") + "/mcp"
        self._client = httpx.Client(timeout=timeout)
        self._session_id: str | None = None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _send(self, payload: dict[str, Any]) -> httpx.Response:
        response = self._client.post(self._endpoint, headers=self._headers(), json=payload)
        for name, value in response.headers.items():
            if name.lower() == "mcp-session-id" and value:
                self._session_id = value
        if response.status_code >= 400:
            raise E2EFailure(f"HTTP {response.status_code} for {payload.get('method')}: {response.text[:500]}")
        return response

    def request(self, method: str, params: dict[str, Any], request_id: int) -> Any:
        response = self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        data = _parse_body(response)
        if "error" in data:
            raise E2EFailure(f"JSON-RPC error for {method}: {data['error']}")
        return data.get("result")

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def close(self) -> None:
        self._client.close()


def _parse_body(response: httpx.Response) -> dict[str, Any]:
    """Parse a JSON-RPC response, whether the server answered JSON or SSE."""
    body = response.text
    if "text/event-stream" in response.headers.get("content-type", ""):
        for line in body.splitlines():
            if line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
                if isinstance(data, dict):
                    return data
        raise E2EFailure(f"no JSON-RPC frame in SSE response: {body[:500]}")
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise E2EFailure(f"unparseable response body: {body[:500]}") from exc
    if not isinstance(data, dict):
        raise E2EFailure(f"expected a JSON object, got: {body[:200]}")
    return data


def run_journey(base_url: str) -> None:
    session = McpHttpSession(base_url)
    try:
        result = session.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "rag-mcp-e2e", "version": "0.1.0"},
            },
            request_id=1,
        )
        if not isinstance(result, dict) or "serverInfo" not in result:
            raise E2EFailure(f"initialize: expected serverInfo, got: {result!r}")
        session.notify("notifications/initialized", {})

        tools = session.request("tools/list", {}, request_id=2)
        names = {str(item.get("name")) for item in _as_list(tools, "tools")}
        missing = [name for name in EXPECTED_TOOLS if name not in names]
        if missing:
            raise E2EFailure(f"tools/list missing expected tools {missing}; got {sorted(names)}")

        _expect_tool_envelope(
            session.request(
                "tools/call",
                {
                    "name": "query_knowledge_base",
                    "arguments": {
                        "query": "pacs credit transfer authorization",
                        "collection_name": "e2e_unseeded_collection",
                    },
                },
                request_id=3,
            ),
            "query_knowledge_base",
        )
        _expect_tool_envelope(
            session.request(
                "tools/call",
                {"name": "get_s3_markdown_document", "arguments": {"s3_uri": "s3://e2e-bucket/missing.md"}},
                request_id=4,
            ),
            "get_s3_markdown_document",
        )
        print("E2E journeys OK: initialize, tools/list (3 tools), structured tools/call envelopes")
    finally:
        session.close()


def _as_list(result: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(result, dict) or not isinstance(result.get(key), list):
        raise E2EFailure(f"expected a list under '{key}', got: {result!r}")
    return [item for item in result[key] if isinstance(item, dict)]


def _expect_tool_envelope(result: Any, tool_name: str) -> None:
    """A tools/call must answer with a non-empty text content envelope.

    The envelope is the contract: success text, or the documented error text
    (the service must fail gracefully — never 5xx or empty).
    """
    if not isinstance(result, dict):
        raise E2EFailure(f"{tool_name}: expected a tools/call result object, got: {result!r}")
    texts = [str(item.get("text", "")) for item in _as_list(result, "content") if item.get("type") == "text"]
    if not any(text.strip() for text in texts):
        raise E2EFailure(f"{tool_name}: empty text content envelope: {result!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9100", help="base URL of the running MCP server")
    args = parser.parse_args()
    try:
        run_journey(str(args.base_url))
    except E2EFailure as exc:
        print(f"E2E FAILED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
