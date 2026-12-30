import uuid
from typing import Any, Dict, List

import structlog
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag_mcp_server.domain.errors import TransientError

logger = structlog.get_logger()


class QdrantDatabaseStore:
    def __init__(self, url: str, api_key: str, collection_name: str, vector_size: int = 1536):
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.client = QdrantClient(url=url, api_key=api_key)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Creates the collection only if it does not exist.

        New schema: named dense vector ("dense") + named sparse vector
        ("sparse", BM25 weights computed in the application -- see
        rag_mcp_server/domain/bm25.py). The sparse config allows hybrid
        queries (prefetch + RRF); collections without sparse weights
        simply work in pure vector mode.
        """
        try:
            if not self.client.collection_exists(self.collection_name):
                logger.info("Tworzenie kolekcji", collection=self.collection_name, dim=self.vector_size)
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={"dense": VectorParams(size=self.vector_size, distance=Distance.COSINE)},
                    sparse_vectors_config={"sparse": SparseVectorParams()},
                )
            else:
                logger.info("Kolekcja już istnieje", collection=self.collection_name)
        except Exception as e:
            logger.error("Błąd inicjalizacji Qdrant", error=str(e))
            raise

    def dense_vector_name(self) -> str | None:
        """Returns the name of the dense vector in the collection schema,
        or None if the collection was created with the old schema
        (a single unnamed vector)."""
        try:
            info = self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                return "dense"
            return None
        except Exception as e:
            logger.warning("Nie udało się odczytać schematu kolekcji", error=str(e))
            return None

    def count(self) -> int:
        """Returns the number of vectors in the collection."""
        try:
            return self.client.count(collection_name=self.collection_name).count
        except Exception:
            return 0

    def insert_batch(self, items: List[Dict[str, Any]]) -> None:
        """
        Inserts a batch of documents into Qdrant.
        Handles ID conversion (Hash -> UUID) and Phrase mapping.
        """
        if not items:
            return

        points = []

        for item in items:
            metadata = item["metadata"]
            raw_id = metadata.get("phrase_metadata_id")

            # 1. ID validation and formatting (Qdrant requires a hyphenated UUID or an int)
            point_id = str(uuid.uuid4())  # Fallback
            if raw_id:
                try:
                    # If the ID is a 32-character MD5 hash, convert it to UUID format (8-4-4-4-12)
                    point_id = str(uuid.UUID(hex=raw_id))
                except ValueError:
                    # If it is not hex, keep it as is (if it is a string) or generate a new one
                    logger.warning("Nieprawidłowy format ID -- generuję nowy UUID", raw_id=str(raw_id))
                    pass

            # 2. Prepare the Payload (flat structure)
            payload = metadata.copy()

            # Ensure the 'phrase' key (content) exists
            if "phrase" not in payload:
                payload["phrase"] = item.get("text", "")

            # 3. Create the point (named vectors: dense + optional sparse)
            # The sparse vector (BM25 weights) is optional -- when absent,
            # the point works in pure vector mode.
            vector: Dict[str, Any] = {"dense": item["vector"]}
            sparse = item.get("sparse")
            if sparse is not None:
                vector["sparse"] = SparseVector(
                    indices=list(sparse.get("indices", [])),
                    values=list(sparse.get("values", [])),
                )
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        try:
            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info("Zapisano wektory", count=len(points), sample_id=str(points[0].id))
        except Exception as e:
            # Vendor error -> domain error at the boundary (retry keys off TransientError).
            logger.error("Błąd zapisu do Qdrant", error=str(e))
            raise TransientError(f"Qdrant: nie udało się zapisać wektorów: {e}") from e

    def search(self, query_vector: List[float], limit: int = 5) -> List[Dict[str, Any]]:
        """
        Searches for similar vectors and returns the mapped results.
        Updated to support the new schema ('phrase' and 'metadata').
        """
        try:
            dense_name = self.dense_vector_name()
            if dense_name is not None:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    using=dense_name,
                    limit=limit,
                    with_payload=True,
                ).points
            else:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=limit,
                    with_payload=True,
                ).points

            output = []
            for p in results:
                payload = p.payload or {}

                # Fetch the content (phrase takes priority over text)
                content = payload.get("phrase") or payload.get("text") or ""

                # Return a consistent structure
                output.append(
                    {
                        "text": content,  # For backward compatibility
                        "metadata": payload,  # Full metadata (source, title, etc.)
                        "score": p.score,
                    }
                )

            return output

        except Exception as e:
            # Vendor error -> domain error at the boundary (retry keys off TransientError).
            logger.error("Błąd wyszukiwania w Qdrant", error=str(e))
            raise TransientError(f"Qdrant: błąd wyszukiwania: {e}") from e
