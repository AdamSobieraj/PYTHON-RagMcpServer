"""Export the MCP tool schemas as JSON (release artifact; CLI).

The MCP tool set is this service's published data contract (the
OpenAPI-equivalent for an MCP server). release.yml exports this JSON as a
release artifact so consumers can generate clients without running the
server.

Usage:
    uv run python -m rag_mcp_server.scripts.export_mcp_tools --output mcp-tools.json
"""

import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path

from fastmcp.tools.base import Tool

from rag_mcp_server.app.server import create_mcp_server

SERVER_ID = "PYTHON-RagMcpServer"
DEFAULT_OUTPUT = "mcp-tools.json"


def _server_version() -> str:
    """Report the installed package version (the released build)."""
    try:
        return importlib.metadata.version(SERVER_ID)
    except importlib.metadata.PackageNotFoundError:
        return "local"


def _tool_entry(tool: Tool) -> dict[str, object]:
    """One exported tool: name, description, and the JSON input schema."""
    mcp_tool = tool.to_mcp_tool()
    entry: dict[str, object] = {
        "name": mcp_tool.name,
        "description": mcp_tool.description or "",
        "inputSchema": mcp_tool.input_schema,
    }
    if mcp_tool.output_schema is not None:
        entry["outputSchema"] = mcp_tool.output_schema
    if mcp_tool.annotations is not None:
        entry["annotations"] = mcp_tool.annotations.model_dump()
    return entry


def _collect_tools() -> list[dict[str, object]]:
    """List the server's tools via the public FastMCP API (no middleware)."""
    mcp = create_mcp_server()
    tools = asyncio.run(mcp.list_tools(run_middleware=False))
    entries = [_tool_entry(tool) for tool in tools]
    entries.sort(key=lambda entry: str(entry["name"]))
    return entries


def _export(output: Path) -> int:
    """Write the schema document to ``output`` and return the tool count."""
    tools = _collect_tools()
    document: dict[str, object] = {
        "server": SERVER_ID,
        "version": _server_version(),
        "protocol": "mcp-streamable-http",
        "generated_by": "rag_mcp_server.scripts.export_mcp_tools",
        "tools": tools,
    }
    payload = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    output.write_text(payload, encoding="utf-8")
    print(f"Exported {len(tools)} MCP tool schemas to {output}")
    return len(tools)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the MCP tool schemas as JSON.")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output file path (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    return _export(Path(args.output))


if __name__ == "__main__":
    raise SystemExit(main())
