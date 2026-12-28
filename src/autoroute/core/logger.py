"""Structured Decision Logging Engine for AutoRoute AI.

Records routing telemetry, standardized decision reasons, adaptive brain generation,
latency breakdown, validation outcomes, and model-aware cost savings in JSONL format.
Thread-safe for concurrent FastAPI workers and compatible with `autoroute-top` TUI.
"""

import logging
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from pydantic import BaseModel, Field

from autoroute.core.config import settings

logger = logging.getLogger("autoroute.telemetry")

_LOG_WRITE_LOCK = threading.Lock()

# Pricing per 1M tokens: (input_usd_per_1m, output_usd_per_1m)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}


class DecisionReason(str, Enum):
    """Standardized routing decision reasons for telemetry & TUI aggregation."""

    CACHE_HIT = "cache_hit"
    LOCAL_ACCEPTED = "local_accepted"
    CANARY_PROBE_ACCEPTED = "canary_probe_accepted"
    CANARY_PROBE_ESCALATED = "canary_probe_escalated"
    AST_VALIDATION_ESCALATED = "ast_validation_escalated"
    EPISODIC_FAILURE_REFLEX = "episodic_failure_reflex"
    ROUTER_CLOUD_DIRECT = "router_cloud_direct"
    LOCAL_ERROR_FALLBACK = "local_error_fallback"
    SHADOW_OVER_ESCALATED = "shadow_over_escalated"
    SHADOW_CONFIRMED_CLOUD = "shadow_confirmed_cloud"


class DecisionLog(BaseModel):
    request_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    prompt_preview: str
    prompt_length: int
    route_chosen: str
    routing_strategy: str
    decision_reason: Union[DecisionReason, str] = DecisionReason.LOCAL_ACCEPTED
    router_confidence: Optional[float] = None
    brain_generation: int = 0
    validation_passed: Optional[bool] = None
    escalated: bool = False
    over_escalated: Optional[bool] = None
    local_latency_ms: Optional[float] = None
    validation_latency_ms: Optional[float] = None
    total_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_saved_usd: float = 0.0


def _resolve_log_path() -> Path:
    configured = getattr(settings, "DECISION_LOG_PATH", None)
    if configured:
        return Path(configured)
    return Path("logs") / "gateway_decisions.jsonl"


def calculate_cost_savings(
    route_chosen: str,
    prompt_tokens: int,
    completion_tokens: int,
    cloud_model: Optional[str] = None,
) -> float:
    """Calculates estimated USD saved when serving locally or via semantic cache
    instead of escalating to the configured cloud model.
    """
    if route_chosen not in ("local", "cache"):
        return 0.0

    target_model = (cloud_model or getattr(settings, "CLOUD_MODEL", "gpt-4o-mini")).lower()

    # Match exact or prefix model pricing, fallback to gpt-4o-mini rates
    input_rate, output_rate = MODEL_PRICING_PER_1M["gpt-4o-mini"]
    for model_key, rates in MODEL_PRICING_PER_1M.items():
        if model_key in target_model:
            input_rate, output_rate = rates
            break

    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * input_rate
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * output_rate
    return round(input_cost + output_cost, 6)


def log_decision_sync(log_entry: DecisionLog, log_path: Optional[Path] = None) -> None:
    """Thread-safely appends a structured decision log entry to JSONL."""
    target_path = log_path or _resolve_log_path()
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = log_entry.model_dump_json() + "\n"
        with _LOG_WRITE_LOCK:
            with open(target_path, "a", encoding="utf-8") as f:
                f.write(payload)
    except Exception as exc:
        logger.warning("Failed to write telemetry decision log: %s", exc)


async def log_decision_async(log_entry: DecisionLog, log_path: Optional[Path] = None) -> None:
    """Async-friendly wrapper for FastAPI BackgroundTasks."""
    log_decision_sync(log_entry, log_path=log_path)


SHADOW_AUDIT_LOG_PATH = Path("logs") / "shadow_audits.jsonl"


class ShadowAuditLog(BaseModel):
    request_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    prompt_preview: str
    detected_language: str
    local_model: str
    local_ast_valid: bool
    over_escalated: bool
    local_latency_ms: float
    brain_generation_after: int
    decision_reason: Union[DecisionReason, str]


def log_shadow_audit_sync(
    audit_entry: ShadowAuditLog,
    log_path: Optional[Path] = None,
) -> None:
    """Thread-safely appends a shadow audit entry to logs/shadow_audits.jsonl."""
    target_path = log_path or SHADOW_AUDIT_LOG_PATH
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = audit_entry.model_dump_json() + "\n"
        with _LOG_WRITE_LOCK:
            with open(target_path, "a", encoding="utf-8") as f:
                f.write(payload)
    except Exception as exc:
        logger.warning("Failed to write shadow audit log: %s", exc)