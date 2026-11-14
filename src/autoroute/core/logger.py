"""Structured Decision Logging Engine for AutoRoute AI.
Records routing telemetry, latency, validation, and cost savings in JSONL format.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field


class DecisionLog(BaseModel):
    request_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    prompt_preview: str
    prompt_length: int
    route_chosen: str
    routing_strategy: str
    validation_passed: Optional[bool] = None
    escalated: bool = False
    local_latency_ms: Optional[float] = None
    validation_latency_ms: Optional[float] = None
    total_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_saved_usd: float = 0.0


# Logs saving folder
LOGS_DIR = Path("logs")
LOGS_FILE = LOGS_DIR / "gateway_decisions.jsonl"


def calculate_cost_savings(route_chosen: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculates estimated USD saved compared to OpenAI gpt-4o-mini pricing.
    gpt-4o-mini rates: $0.15 per 1M input tokens, $0.60 per 1M output tokens.
    """
    if route_chosen == "local":
        input_cost = (prompt_tokens / 1_000_000.0) * 0.15
        output_cost = (completion_tokens / 1_000_000.0) * 0.60
        return round(input_cost + output_cost, 6)
    return 0.0


def log_decision_sync(log_entry: DecisionLog):
    """Appends a decision log entry to the gateway_decisions.jsonl file."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_FILE, "a", encoding="utf-8") as f:
        f.write(log_entry.model_dump_json() + "\n")