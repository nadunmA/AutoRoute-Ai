"""Machine Learning Adaptive Router (Approach E) for AutoRoute AI.
Loads the trained Scikit-learn pipeline and predicts local success probability.
"""

from pathlib import Path
from typing import Tuple
import joblib
from autoroute.core.config import settings
from autoroute.router.heuristics import route_heuristic

MODEL_PATH = Path("models/router.joblib")

# Load model once at startup (In-Memory Singleton)
_ml_pipeline = None

if MODEL_PATH.exists():
    try:
        _ml_pipeline = joblib.load(MODEL_PATH)
        print(f"✅ [ML Router] Successfully loaded model from {MODEL_PATH}")

    except Exception as e:
        print(f"⚠️ [ML Router] Failed to load model ({e}). Fallback to heuristics.")

else:
    print(f"⚠️ [ML Router] Model not found at {MODEL_PATH}. Fallback to heuristics.")


def route_adaptive(prompt: str, threshold: float = 0.55) -> Tuple[str, float, str]:
    """Evaluates prompt using the trained ML model.
    Returns:
        target_route: 'local' | 'cloud'
        probability: float (confidence that local model can pass)
        reason: str
    """

    global _ml_pipeline

    # Fallback to heuristics if ML model is missing
    if _ml_pipeline is None:
        route, reason = route_heuristic(prompt)
        return route, 0.5, f"Heuristic fallback: {reason}"

    # Strip benchmark wrapper prefix so TF-IDF features match training data
    clean_prompt = prompt.replace("Complete the following Python function:\n\n", "").strip()

    # Predict the probability of a local pass (ranging from 0.0 to 1.0)
    probabilities = _ml_pipeline.predict_proba([clean_prompt])[0]
    prob_local_pass = float(probabilities[1])

    # Route to local SLM if probability meets/exceeds threshold; otherwise fallback to cloud
    if prob_local_pass >= threshold:
        return (
            "local",
            prob_local_pass,
            f"ML Router confident in Local SLM (P={prob_local_pass*100:.1f}% >= {threshold*100:.0f}%)",
        )
    else:
        return (
            "cloud",
            prob_local_pass,
            f"ML Router predicts Local SLM risk (P={prob_local_pass*100:.1f}% < {threshold*100:.0f}%), routing to Cloud",
        )