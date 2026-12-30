"""Domain: data transfer object for a point retrieved from a vector store.

The feature layer maps the vector-store vendor's scored-point model to this
plain domain type, so domain and feature code never need to import vendor
SDK types (DTO mapping is the feature slice's job).
"""

from typing import NamedTuple


class RetrievedPoint(NamedTuple):
    """A scored, retrieved point (domain view)."""

    id: str
    score: float
