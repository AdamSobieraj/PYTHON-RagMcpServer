"""Entry point: run the MCP server (`python -m rag_mcp_server`)."""

from rag_mcp_server.app.server import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
