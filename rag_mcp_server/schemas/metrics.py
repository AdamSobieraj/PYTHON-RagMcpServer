import json
from dataclasses import asdict, dataclass

# NOTE: ``timestamp`` is stored as an ISO-8601 *string* everywhere (the Clock
# port produces local naive datetimes; the file store persists strings). Row
# mappers normalise Postgres timestamps (datetime) to ISO strings before
# mapping into these dataclasses.


@dataclass
class CostMetrics:
    """
    Token usage and cost for one model usage in one system section.

    Sections:
        embedding          - LocalEmbeddingClient (input tokens only)
        chunking_agentic   - LLM calls in NewAgenticStrategy
        agent_generation   - final answer generation (AnalysisAgent)

    Costs (USD) are computed from the COST section in .env
    (COST_INPUT_PER_MTOKEN / COST_OUTPUT_PER_MTOKEN).
    """

    model: str
    section: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    # Required: the timestamp always comes from the Clock port (no datetime.now()).
    timestamp: str
    cost_input: float | None = None
    cost_output: float | None = None
    cost_total: float | None = None
    provider: str | None = None
    metadata: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        """Converts the model to a dictionary for database storage"""
        return {
            "model": self.model,
            "section": self.section,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "timestamp": self.timestamp,
            "cost_input": self.cost_input,
            "cost_output": self.cost_output,
            "cost_total": self.cost_total,
            "provider": self.provider,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class RetrievalMetrics:
    """
    Metrics for the retrieval phase.

    strategy: "dense" (pure vector) or "hybrid" (dense + sparse BM25 fused with
    RRF) -- A/B label for experiment E5.
    retrieved_ids: IDs of the retrieved points (top-k), used for post-hoc
    Recall@k evaluation.
    id: the storage row id (set by row mappers when reading back; None on insert).
    """

    query: str
    collection_name: str
    num_results: int
    top_scores: list[float]
    avg_score: float
    latency_ms: int
    timestamp: str
    id: int | None = None
    embedding_latency_ms: int | None = None
    search_latency_ms: int | None = None
    strategy: str = "dense"
    retrieved_ids: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class GenerationMetrics:
    """Metrics for the generation phase"""

    query: str
    answer: str
    context_length: int | None = None
    tokens_used: int | None = None
    latency_ms: int | None = None
    cost: float | None = None
    timestamp: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class FullRAGMetrics:
    """
    Metrics for the entire RAG pipeline.
    retrieval_id / generation_id: links to existing rows
    (when set, insert_full_metrics does not duplicate them).
    """

    retrieval: RetrievalMetrics
    generation: GenerationMetrics | None = None
    total_latency_ms: int | None = None
    retrieval_id: int | None = None
    generation_id: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "retrieval": self.retrieval.to_dict(),
            "generation": self.generation.to_dict() if self.generation else None,
            "total_latency_ms": self.total_latency_ms,
            "retrieval_id": self.retrieval_id,
            "generation_id": self.generation_id,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class ChunkingRunMetrics:
    """
    Metrics of a single chunking run (experiments E1-E4).
    Scope: identification + configuration (reproducibility)
    + quality (E1) + cost (E2) + time.
    """

    experiment_id: str
    strategy: str
    source: str
    num_chunks: int
    timestamp: str
    category: str | None = None
    # Configuration (reproducibility)
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    batch_size: int | None = None
    force_refresh: bool | None = None
    embedding_model: str | None = None
    llm_model: str | None = None
    python_version: str | None = None
    # Chunking quality (E1)
    avg_chunk_len: float | None = None
    max_chunk_len: int | None = None
    # Standard deviation of chunk lengths (H5/PB6 - length stability)
    std_chunk_len: float | None = None
    empty_chunks: int | None = None
    too_short_chunks: int | None = None
    over_limit_chunks: int | None = None
    over_limit_ratio: float | None = None
    coverage: float | None = None
    coherence: float | None = None
    # Cost (E2)
    embedding_http_requests: int | None = None
    texts_embedded: int | None = None
    llm_calls: int | None = None
    fallbacks: int | None = None
    # Time
    chunking_ms: float | None = None
    embedding_ms: float | None = None
    storage_ms: float | None = None
    total_ms: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class MetricsStats:
    """Aggregated metrics statistics"""

    total_queries: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_score: float
    avg_results: float
    queries_no_results: int
    per_collection: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
