"""Shared: token-usage estimation and cost-logging helpers.

Prices come from the validated settings (USD per 1M tokens):
    COST_INPUT_PER_MTOKEN / COST_OUTPUT_PER_MTOKEN
Sections:
    embedding          - LocalEmbeddingClient (input tokens only)
    chunking_agentic   - LLM calls in NewAgenticStrategy
    agent_generation   - final answer generation (AnalysisAgent)
"""

from datetime import datetime
from typing import Optional

import structlog

from rag_mcp_server.bootstrap import get_repository
from rag_mcp_server.config import get_settings
from rag_mcp_server.schemas.metrics import CostMetrics

logger = structlog.get_logger()


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate (chars/4) for use when the provider does not
    report usage. Industry-standard heuristic - good enough for costing.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def log_cost_usage(
    model: str,
    section: str,
    now: datetime,
    input_tokens: int = 0,
    output_tokens: int = 0,
    provider: Optional[str] = None,
    metadata: Optional[dict[str, object]] = None,
    estimated: bool = False,
) -> None:
    """
    Log token usage + cost for one model usage in one system section.

    Costs (USD) are ALWAYS computed from the validated settings
    (COST_INPUT_PER_MTOKEN / COST_OUTPUT_PER_MTOKEN) - also when the
    token counts are estimated (estimated=True, stored in metadata).
    Never raises - metrics must not break the pipeline.
    Rows land in the rag_cost_metrics table.
    """
    try:
        input_tokens = int(input_tokens or 0)
        output_tokens = int(output_tokens or 0)
        if input_tokens <= 0 and output_tokens <= 0:
            return  # nothing to measure and nothing to estimate

        if estimated:
            metadata = dict(metadata or {})
            metadata["estimated"] = True

        settings = get_settings()
        cost_in = round(input_tokens / 1_000_000.0 * settings.cost_input_per_mtoken, 8)
        cost_out = round(output_tokens / 1_000_000.0 * settings.cost_output_per_mtoken, 8)

        metrics = CostMetrics(
            model=model or "unknown",
            section=section,
            timestamp=now.isoformat(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_input=cost_in,
            cost_output=cost_out,
            cost_total=round(cost_in + cost_out, 8),
            provider=provider,
            metadata=metadata,
        )
        repo = get_repository()
        repo.insert_cost_metrics(metrics)
        logger.debug(
            "Cost usage zapisane",
            section=section,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated=estimated,
        )
    except Exception as e:
        logger.warning("Zapis cost usage nie powiodl sie (non-fatal)", error=str(e))
