"""Build/refresh the BM25 sparse index for a Qdrant collection (dev CLI)."""

import argparse
import logging
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the BM25 sparse index for a Qdrant collection.")
    parser.add_argument("collection", help="Qdrant collection name")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import qdrant_client

    from rag_mcp_server.config import get_settings

    settings = get_settings()
    url = settings.qdrant_url
    if not url:
        print("Missing QDRANT_URL/QDRANT_API in configuration", file=sys.stderr)
        return 1

    from rag_mcp_server.adapters.clock.system import SystemClock
    from rag_mcp_server.adapters.qdrant.sparse import build_sparse_vectors

    client = qdrant_client.QdrantClient(url=url, api_key=settings.qdrant_api_key)
    build_sparse_vectors(client, args.collection, SystemClock().now())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
