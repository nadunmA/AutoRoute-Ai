"""Unit tests for Async Shadow Auditing (Over-Escalation Detection)."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from autoroute.api import app as app_module
from autoroute.cache.semantic_cache import SemanticCache
from autoroute.core.config import settings
from autoroute.core.logger import DecisionReason
from autoroute.router.adaptive_brain import AdaptiveBrain


@pytest.mark.asyncio
async def test_shadow_audit_detects_over_escalation_and_updates_brain(tmp_path: Path):
    """Valid local AST output on a pre_routed_cloud prompt flags over_escalated=True and teaches brain."""
    brain = AdaptiveBrain(model_path=tmp_path / "test_brain.joblib")
    cache = SemanticCache(db_path=str(tmp_path / "test_cache.db"))
    log_path = tmp_path / "shadow_audits.jsonl"

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(
        return_value={
            "content": "```python\ndef add(a, b):\n    return a + b\n```",
            "latency_ms": 42.5,
            "model": "qwen2.5-coder:1.5b",
            "prompt_tokens": 10,
            "completion_tokens": 12,
        }
    )

    result = await app_module.run_shadow_audit(
        user_prompt="Write a Python function to add two numbers",
        messages_payload=[{"role": "user", "content": "Write a Python function to add two numbers"}],
        detected_lang="python",
        temperature=0.2,
        request_id="req-shadow-1",
        client=mock_client,
        brain=brain,
        cache=cache,
        log_path=log_path,
    )

    assert result is not None
    assert result.over_escalated is True
    assert result.local_ast_valid is True
    assert result.decision_reason == DecisionReason.SHADOW_OVER_ESCALATED
    assert brain.generation == 1
    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert '"over_escalated":true' in content


@pytest.mark.asyncio
async def test_shadow_audit_confirms_cloud_on_invalid_syntax(tmp_path: Path):
    """Broken local AST output confirms cloud routing and records failure pattern."""
    brain = AdaptiveBrain(model_path=tmp_path / "test_brain.joblib")
    cache = SemanticCache(db_path=str(tmp_path / "test_cache.db"))
    log_path = tmp_path / "shadow_audits.jsonl"

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(
        return_value={
            "content": "```python\ndef broken(\n return\n```",
            "latency_ms": 55.0,
            "model": "qwen2.5-coder:1.5b",
            "prompt_tokens": 10,
            "completion_tokens": 6,
        }
    )

    result = await app_module.run_shadow_audit(
        user_prompt="Implement a complex distributed lock manager",
        messages_payload=[{"role": "user", "content": "Implement a complex distributed lock manager"}],
        detected_lang="python",
        temperature=0.2,
        request_id="req-shadow-2",
        client=mock_client,
        brain=brain,
        cache=cache,
        log_path=log_path,
    )

    assert result is not None
    assert result.over_escalated is False
    assert result.local_ast_valid is False
    assert result.decision_reason == DecisionReason.SHADOW_CONFIRMED_CLOUD
    assert brain.generation == 1
    assert log_path.exists()
    assert '"over_escalated":false' in log_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_shadow_audit_handles_ollama_failure_gracefully(tmp_path: Path):
    """An offline Ollama or timeout during shadow auditing must never raise."""
    brain = AdaptiveBrain(model_path=tmp_path / "test_brain.joblib")
    cache = SemanticCache(db_path=str(tmp_path / "test_cache.db"))
    log_path = tmp_path / "shadow_audits.jsonl"

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(side_effect=RuntimeError("Ollama offline"))

    result = await app_module.run_shadow_audit(
        user_prompt="Write a helper function",
        messages_payload=[{"role": "user", "content": "Write a helper function"}],
        detected_lang="python",
        temperature=0.2,
        request_id="req-shadow-3",
        client=mock_client,
        brain=brain,
        cache=cache,
        log_path=log_path,
    )

    assert result is None
    assert brain.generation == 0
    assert not log_path.exists()


def test_should_shadow_audit_filtering(monkeypatch):
    """Verifies shadow audit triggers only on eligible pre_routed_cloud requests."""
    monkeypatch.setattr(settings, "ENABLE_SHADOW_AUDIT", True)
    monkeypatch.setattr(settings, "SHADOW_AUDIT_RATE", 1.0)

    assert app_module._should_shadow_audit("adaptive", "pre_routed_cloud", has_tools=True) is False
    assert app_module._should_shadow_audit("always_cloud", "pre_routed_cloud", has_tools=False) is False
    assert app_module._should_shadow_audit("adaptive", "episodic_failure_bypass", has_tools=False) is False
    assert app_module._should_shadow_audit("adaptive", "pre_routed_cloud", has_tools=False) is True

    monkeypatch.setattr(settings, "ENABLE_SHADOW_AUDIT", False)
    assert app_module._should_shadow_audit("adaptive", "pre_routed_cloud", has_tools=False) is False
