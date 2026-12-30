"""Initialize the RAG metrics storage (dev CLI)."""

import logging
import sys

from rag_mcp_server.bootstrap import get_repository

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    stream=sys.stderr,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Initialize the RAG metrics storage."""

    print("=" * 70)
    print("         RAG METRICS DATABASE INITIALIZATION")
    print("=" * 70)

    repository = None
    try:
        repository = get_repository()

        print(f"\n[INFO] Storage type: {repository.__class__.__name__}")

        print("\n[1/2] Testing the connection...")
        if not repository.test_connection():
            print("\n[ERROR] Could not connect to storage.")
            print("Check the configuration in .env")
            sys.exit(1)

        print("[OK] Connection works")

        print("\n[2/2] Initializing schema...")
        if not repository.initialize_schema():
            print("\n[ERROR] Could not initialize the schema.")
            sys.exit(1)

        print("[OK] Schema initialized")

        print("\n" + "=" * 70)
        print("         INITIALIZATION COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print("\nYou can now run:")
        print("  python -m rag_mcp_server")
        print("=" * 70)

    except Exception as exc:
        print(f"\n[ERROR] Initialization error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if repository is not None:
            try:
                repository.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
