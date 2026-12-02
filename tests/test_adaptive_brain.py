"""Unit tests for the 3-Layer Adaptive Self-Learning Brain and Episodic Failure Memory."""

from pathlib import Path
from autoroute.cache.semantic_cache import SemanticCache
from autoroute.router.adaptive_brain import AdaptiveBrain


def test_online_learning_increments_generation_and_persists(tmp_path: Path):
    """Layer 1: Verifies SGDClassifier.partial_fit updates weights and persists state."""
    model_file = tmp_path / "test_online_brain.joblib"
    brain = AdaptiveBrain(model_path=model_file)

    assert brain.generation == 0

    brain.learn_from_feedback("Write a python function to reverse a list", passed_ast=True)
    brain.learn_from_feedback("Implement a distributed Raft consensus state machine", passed_ast=False)

    assert brain.generation == 2
    assert model_file.exists()

    # Reload from disk and confirm state persisted
    reloaded = AdaptiveBrain(model_path=model_file)
    assert reloaded.generation == 2


def test_episodic_failure_memory_triggers_cloud_bypass(tmp_path: Path):
    """Layer 3 (Amygdala Reflex): Similar failed prompt bypasses local SLM directly to Cloud."""
    cache = SemanticCache(db_path=str(tmp_path / "test_cache.db"))
    brain = AdaptiveBrain(model_path=tmp_path / "test_brain.joblib")

    hard_prompt = "Implement a lock-free concurrent B+Tree index in Rust with WAL recovery"
    cache.record_failure(hard_prompt, language="rust", error_reason="ast_fail")

    # Paraphrased version of the same hard prompt
    similar_prompt = "Write a lock-free concurrent B+Tree index in Rust with WAL recovery"
    route, prob, reason, decision_code = brain.decide_route(similar_prompt, cache=cache)

    assert route == "cloud"
    assert decision_code == "episodic_failure_bypass"
    assert prob == 0.0