"""Machine Learning Router Training Pipeline for AutoRoute AI.
Trains a balanced Logistic Regression classifier on HumanEval baseline telemetry
to predict whether a local Small Language Model (SLM) can pass a coding prompt.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline


DATASET_PATH = Path("data/humaneval_baseline.jsonl")
MODEL_DIR = Path("models")
MODEL_SAVE_PATH = MODEL_DIR / "router.joblib"

def load_dataset() -> pd.DataFrame:
    """Loads and formats the labeled benchmark dataset."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}!")

    records = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))


    df = pd.DataFrame(records)

    # Label: 1 if passed (Local can solve), 0 if failed (Needs Cloud)
    df["label"] = df["passed"].astype(int)
    return df


def train_router():
    print("=" * 65)
    print("🧠 AutoRoute AI - ML Router Training (Approach E)")
    print("=" * 65)

    df = load_dataset()
    print(f"Loaded {len(df)} labeled coding problems.")
    print(f"Class Distribution: {df['label'].value_counts().to_dict()}")
    print("  -> Label 1 (Local Pass) :", sum(df["label"] == 1))
    print("  -> Label 0 (Local Fail) :", sum(df["label"] == 0))

    X = df["prompt"]
    y = df["label"]

    # Stratified Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\nSplit: {len(X_train)} Training samples | {len(X_test)} Held-out Test samples")

    # Production ML Pipeline (Feature Extraction + Balanced Logistic Regression)
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=400,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.2,
                    max_iter=1000,
                    class_weight="balanced",  # Automatically balances 112 vs 52 ratio
                    random_state=42,
                ),
            ),
        ]
    )

    # 5-Fold Stratified Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")

    # Train on Full Training Set
    pipeline.fit(X_train, y_train)

    # Evaluate on Unseen Held-out Test Set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 65)
    print("📊 HELD-OUT TEST EVALUATION METRICS")
    print("=" * 65)
    print(f"Accuracy  : {acc * 100:.1f}%")
    print(f"Precision : {prec * 100:.1f}%  (When Router predicts Local, how often is it right?)")
    print(f"Recall    : {rec * 100:.1f}%  (How many solvables did Router retain locally?)")
    print(f"F1-Score  : {f1 * 100:.1f}%")
    print(f"ROC-AUC   : {roc_auc:.3f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred, target_names=["Fail (Cloud)", "Pass (Local)"]))

    # Save Trained Pipeline to disk
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"✅ Model successfully exported to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_router()