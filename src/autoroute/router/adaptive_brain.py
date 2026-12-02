"""3-Layer Adaptive Self-Learning Brain for AutoRoute AI.

Layer 1: Online SGD Logistic Regression (`HashingVectorizer` + `SGDClassifier.partial_fit`)
Layer 2: Contextual Bandit (epsilon-greedy canary exploration near decision boundary)
Layer 3: Episodic Failure-Pattern Memory (pre-emptive Cloud bypass via vector similarity)
"""

from collections import deque
from pathlib import Path
import random
import threading
from typing import Deque, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from autoroute.cache.semantic_cache import SemanticCache
from autoroute.core.config import settings
from autoroute.router.ml_router import route_adaptive

ONLINE_MODEL_PATH = Path("models/online_brain.joblib")
CLASSES = np.array([0, 1])


class AdaptiveBrain:
    """Thread-safe continual online router blending offline ML wisdom with live AST feedback."""

    def __init__(self, model_path: Path = ONLINE_MODEL_PATH):
        self.model_path = model_path
        self._lock = threading.Lock()

        # Stateless n-gram tokenizer suitable for continual streaming text
        self.vectorizer = HashingVectorizer(
            n_features=2**14,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )
        # Online Logistic Regression via Stochastic Gradient Descent
        self.online_clf = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=0.05,
            random_state=42,
        )
        self.generation: int = 0
        self._is_fitted: bool = False
        self._replay_buffer: Deque[Tuple[str, int]] = deque(maxlen=64)

        self._load_state()

    def _load_state(self):
        if self.model_path.exists():
            try:
                state = joblib.load(self.model_path)
                self.online_clf = state["clf"]
                self.generation = int(state.get("generation", 0))
                self._is_fitted = bool(state.get("is_fitted", False))
                self._replay_buffer = deque(state.get("replay", []), maxlen=64)
            except Exception:
                pass

    def _save_state(self):
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "clf": self.online_clf,
                    "generation": self.generation,
                    "is_fitted": self._is_fitted,
                    "replay": list(self._replay_buffer),
                },
                self.model_path,
            )
        except Exception:
            pass

    def decide_route(
        self,
        prompt: str,
        threshold: Optional[float] = None,
        cache: Optional[SemanticCache] = None,
    ) -> Tuple[str, float, str, str]:
        """Determines optimal route using all 3 adaptive layers.

        Returns:
            (target_route, blended_prob, human_reason, decision_reason_code)
        """
        thresh = threshold if threshold is not None else settings.ROUTER_PROBABILITY_THRESHOLD

        # Layer 3: Episodic Failure Memory ("Amygdala Reflex")
        if cache is not None and settings.ENABLE_ONLINE_LEARNING:
            matched_fail, fail_sim = cache.has_similar_failure(
                prompt,
                failure_threshold=settings.FAILURE_SIMILARITY_THRESHOLD,
            )
            if matched_fail:
                return (
                    "cloud",
                    0.0,
                    f"Episodic Failure Memory bypass (sim={fail_sim:.2f} >= {settings.FAILURE_SIMILARITY_THRESHOLD})",
                    "episodic_failure_bypass",
                )

        # Base offline ML prediction (TF-IDF + One-Hot Logistic Regression)
        _, p_static, base_reason = route_adaptive(prompt, threshold=thresh)
        blended_prob = p_static

        # Layer 1: Blend offline model with online SGD learner (up to 35% online weight)
        if settings.ENABLE_ONLINE_LEARNING and self._is_fitted:
            X = self.vectorizer.transform([prompt])
            with self._lock:
                p_online = float(self.online_clf.predict_proba(X)[0][1])
            alpha = min(0.35, self.generation * 0.02)
            blended_prob = ((1.0 - alpha) * p_static) + (alpha * p_online)

        if blended_prob >= thresh:
            return (
                "local",
                blended_prob,
                f"Adaptive Brain Gen-{self.generation} confident in Local (P={blended_prob*100:.1f}%)",
                "pre_routed_local",
            )

        # Layer 2: Contextual Bandit Canary Exploration near boundary (0.40 <= P < thresh)
        if (
            settings.ENABLE_ONLINE_LEARNING
            and 0.40 <= blended_prob < thresh
            and random.random() < settings.CANARY_EXPLORATION_RATE
        ):
            return (
                "local",
                blended_prob,
                f"Canary Bandit probe exploring Local SLM (P={blended_prob*100:.1f}%)",
                "canary_probe",
            )

        return (
            "cloud",
            blended_prob,
            f"{base_reason} (Blended P={blended_prob*100:.1f}%)",
            "pre_routed_cloud",
        )

    def learn_from_feedback(self, prompt: str, passed_ast: bool):
        """Updates online weights in <1ms using AST validation feedback + Experience Replay."""
        if not settings.ENABLE_ONLINE_LEARNING or not prompt.strip():
            return

        label = 1 if passed_ast else 0
        with self._lock:
            batch_prompts = [prompt]
            batch_labels = [label]

            # Mix up to 2 past samples from replay buffer to prevent catastrophic forgetting
            if len(self._replay_buffer) >= 2:
                for past_p, past_y in random.sample(list(self._replay_buffer), k=2):
                    batch_prompts.append(past_p)
                    batch_labels.append(past_y)

            X_batch = self.vectorizer.transform(batch_prompts)
            y_batch = np.array(batch_labels, dtype=int)

            if not self._is_fitted:
                self.online_clf.partial_fit(X_batch, y_batch, classes=CLASSES)
                self._is_fitted = True
            else:
                self.online_clf.partial_fit(X_batch, y_batch)

            self._replay_buffer.append((prompt, label))
            self.generation += 1
            self._save_state()


# Singleton instance
adaptive_brain = AdaptiveBrain()