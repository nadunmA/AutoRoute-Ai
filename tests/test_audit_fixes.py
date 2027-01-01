"""Regression tests for v0.4.1 audit hardening fixes."""

import sqlite3
from pathlib import Path

import pytest
import yaml

from autoroute.cache.semantic_cache import SemanticCache
from autoroute.core.config import Settings, YamlConfigSettingsSource
from autoroute.providers.openai_client import CloudConfigurationError, OpenAIClient


def test_semantic_cache_scopes_by_system_and_conversation_history(tmp_path: Path):
    """Identical follow-ups like 'add tests for it' must not bleed across different histories."""
    cache = SemanticCache(db_path=str(tmp_path / "scoped_cache.db"))

    conv_python = [
        {"role": "system", "content": "You are a Python engineer."},
        {"role": "user", "content": "def add(a, b): return a + b"},
        {"role": "assistant", "content": "Looks good."},
        {"role": "user", "content": "add tests for it"},
    ]
    conv_go = [
        {"role": "system", "content": "You are a Go engineer."},
        {"role": "user", "content": "func Add(a, b int) int { return a + b }"},
        {"role": "assistant", "content": "Looks good."},
        {"role": "user", "content": "add tests for it"},
    ]
    single_turn_a = [{"role": "user", "content": "Write a python function to reverse a string"}]
    single_turn_b = [{"role": "user", "content": "Python code to reverse a string"}]

    ctx_py = SemanticCache.compute_context_hash(conv_python)
    ctx_go = SemanticCache.compute_context_hash(conv_go)
    ctx_single_a = SemanticCache.compute_context_hash(single_turn_a)
    ctx_single_b = SemanticCache.compute_context_hash(single_turn_b)

    assert ctx_py != ctx_go
    assert ctx_single_a == "default"
    assert ctx_single_b == "default"

    cache.set("add tests for it", "def test_add(): assert add(1, 2) == 3", "local", 20, context_hash=ctx_py)
    assert cache.get("add tests for it", context_hash=ctx_py) is not None
    assert cache.get("add tests for it", context_hash=ctx_go) is None

    # Single-turn semantic similarity still hits when context matches
    cache.set("Write a python function to reverse a string", "def rev(s): return s[::-1]", "local", 15, context_hash=ctx_single_a)
    hit = cache.get("Python code to reverse a string", context_hash=ctx_single_b)
    assert hit is not None


def test_semantic_cache_migrates_legacy_db_without_context_hash(tmp_path: Path):
    """Existing SQLite semantic_cache tables missing `context_hash` must migrate cleanly."""
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                embedding BLOB NOT NULL,
                response_content TEXT NOT NULL,
                model_used TEXT NOT NULL,
                tokens_saved INTEGER NOT NULL,
                hit_count INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            );
            """
        )

    cache = SemanticCache(db_path=str(db_path))
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(semantic_cache);").fetchall()}
    assert "context_hash" in cols
    assert cache.context_hashes == []


def test_threshold_consistency_between_yaml_and_settings():
    """Config defaults and autoroute.yaml must align on calibrated 0.65 threshold and mock opt-in."""
    yaml_data = yaml.safe_load(Path("autoroute.yaml").read_text(encoding="utf-8"))
    assert yaml_data["routing"]["probability_threshold"] == 0.65
    assert yaml_data["cloud"]["enable_mock_fallback"] is False

    yaml_src = YamlConfigSettingsSource(Settings, yaml_path="autoroute.yaml")()
    assert yaml_src["ROUTER_PROBABILITY_THRESHOLD"] == 0.65
    assert yaml_src["ENABLE_MOCK_CLOUD"] is False


@pytest.mark.asyncio
async def test_openai_client_raises_without_key_unless_mock_explicitly_enabled():
    """Missing OPENAI_API_KEY must fail loudly instead of returning fake `return True` code."""
    strict_client = OpenAIClient(
        api_key="",
        base_url="https://api.openai.com/v1",
        enable_mock=False,
    )
    with pytest.raises(CloudConfigurationError):
        await strict_client.chat([{"role": "user", "content": "hello"}])

    with pytest.raises(CloudConfigurationError):
        async for _ in strict_client.chat_stream([{"role": "user", "content": "hello"}]):
            pass

    mock_client = OpenAIClient(
        api_key="",
        base_url="https://api.openai.com/v1",
        enable_mock=True,
    )
    res = await mock_client.chat([{"role": "user", "content": "hello"}])
    assert res["model"].endswith("-simulated")


def test_gateway_returns_401_on_missing_cloud_key(monkeypatch):
    """Non-streaming cloud route returns HTTP 401 instead of fake mock code when unconfigured."""
    import json
    from fastapi.testclient import TestClient
    from autoroute.api import app as app_module
    from autoroute.core.config import settings

    heldout = json.loads(Path("models/humaneval_heldout_ids.json").read_text(encoding="utf-8"))
    assert heldout["count"] == 32

    strict_client = OpenAIClient(api_key="", base_url="https://api.openai.com/v1", enable_mock=False)
    monkeypatch.setattr(app_module, "openai_client", strict_client)
    monkeypatch.setattr(settings, "ROUTING_STRATEGY", "always_cloud")
    monkeypatch.setattr(settings, "ENABLE_SEMANTIC_CACHE", False)
    monkeypatch.setattr(settings, "ENABLE_SHADOW_AUDIT", False)

    client = TestClient(app_module.app)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "autoroute-default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401
    assert "OPENAI_API_KEY" in resp.json()["detail"]
