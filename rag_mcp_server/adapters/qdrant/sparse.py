"""Adapter: BM25 sparse-vector build over a Qdrant collection.

The qdrant-client SDK is a vendor dependency and belongs in adapters/ only
-- the pure BM25 math stays in ``domain.bm25``. This module is the one place
that scrolls a collection, builds the sparse weights and writes them back.

Post-ingestion BM25 pass (NOT part of the chunking pipeline, so E2
storage/total times are unaffected):

1. scroll the collection (payload field "phrase"),
2. build the index over the raw chunk text (domain ``Bm25Index``),
3. save the index JSON (must be identical at query time),
4. write per-point BM25 weights via ``update_vectors`` (sparse).
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import structlog
from qdrant_client import QdrantClient
from qdrant_client.models import PointVectors, SparseVector, Vector

from rag_mcp_server.domain.bm25 import Bm25Index, index_path_for

logger = structlog.get_logger()


def build_sparse_vectors(
    client: QdrantClient,
    collection_name: str,
    now: datetime,
    index_path: Optional[Path] = None,
    scroll_batch: int = 512,
    update_batch: int = 500,
) -> Bm25Index:
    """Build BM25 sparse weights for a collection and persist the index.

    ``now`` comes from the Clock port (required -- no wall-clock fallback
    inside the build path).
    """
    index_path = index_path or index_path_for(collection_name)

    # 1. Scroll the whole collection
    documents: list[tuple[str, str]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=scroll_batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            text = payload.get("phrase") or payload.get("text") or ""
            documents.append((str(p.id), text))
        if offset is None:
            break
    if not documents:
        raise RuntimeError(f"Kolekcja '{collection_name}' jest pusta -- nic do zaindeksowania.")

    # 2. Build
    index = Bm25Index(collection_name)
    index.build(documents)

    # 3. Persist
    index.save(index_path, created_at=now)

    # 4. Write sparse vectors in batches
    updated = 0
    skipped = 0
    batch: list[PointVectors] = []
    for point_id, text in documents:
        indices, values = index.point_weights(text)
        if not indices:
            # Empty sparse vector (chunk tokenizes to no vocab terms, e.g.
            # stopword-only / number-only text). Qdrant rejects an empty
            # sparse vector via update_vectors ("must specify vectors to
            # update for point"). Such a chunk carries no lexical signal and
            # is reachable via the dense path only, so it is skipped here.
            skipped += 1
            continue
        vector: dict[str, Vector] = {"sparse": SparseVector(indices=indices, values=values)}
        batch.append(PointVectors(id=point_id, vector=vector))
        if len(batch) >= update_batch:
            client.update_vectors(collection_name=collection_name, points=batch)
            updated += len(batch)
            batch = []
            logger.info("BM25: zapisano wektory sparse (partia)", updated=updated, total=len(documents))
    if batch:
        client.update_vectors(collection_name=collection_name, points=batch)
        updated += len(batch)
    logger.info(
        "BM25: gotowe -- punkty z wagami sparse",
        updated=updated,
        collection=collection_name,
        skipped=skipped if skipped else None,
    )
    return index
