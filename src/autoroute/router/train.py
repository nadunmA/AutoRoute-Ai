import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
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


HUMANEVAL_PATH = Path("data/humaneval_baseline.jsonl")
POLYGLOT_PATH = Path("data/polyglot_benchmark.jsonl")
MODEL_DIR = Path("models")
MODEL_SAVE_PATH = MODEL_DIR / "router.joblib"

def load_dataset() -> pd.DataFrame:
    """Loads and merges HumanEval Python data with multi-language polyglot data."""
    records = []

    # 1. Load HumanEval Python Baseline Data (164 tasks)
    if HUMANEVAL_PATH.exists():
        with open(HUMANEVAL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    records.append({
                        "prompt": item["prompt"],
                        "language": "python",
                        "category": "algorithm",
                        "label": int(item.get("passed", 0)),
                    })

    # 2. Load Polyglot Multi-Language Data (JS, Java, Spring Boot, Go)
    if POLYGLOT_PATH.exists():
        with open(POLYGLOT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    
    if not records:
        raise FileNotFoundError("No benchmark data found in data/ directory!")
    
    df = pd.DataFrame(records)
    # Deduplicate prompts if any
    df = df.drop_duplicates(subset=["prompt"]).reset_index(drop=True)
    return df


def train_router():
    print("=" * 65)
    print("🧠 AutoRoute AI - Hybrid Polyglot ML Router Training")
    print("=" * 65)

    df = load_dataset()
    print(f"Loaded {len(df)} total multi-language coding problems.")
    print(f"Languages: {df['language'].value_counts().to_dict()}")
    print(f"Class Distribution: {df['label'].value_counts().to_dict()}")
    print("  -> Label 1 (Local Pass) :", sum(df["label"] == 1))
    print("  -> Label 0 (Local Fail) :", sum(df["label"] == 0))

    X = df[["prompt", "language", "category"]]
    y = df["label"]

    # Stratified Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\nSplit: {len(X_train)} Training samples | {len(X_test)} Held-out Test samples")


    # Production Hybrid Feature Preprocessor (Data Preprocessing Pipeline)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=800,
                    sublinear_tf=True,
                ),
                "prompt",
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["language", "category"],
            ),
        ]
    )

    # Complete ML Pipeline
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=1.2,
                    max_iter=1000,
                    class_weight="balanced",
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
    print(f"Precision : {prec * 100:.1f}%")
    print(f"Recall    : {rec * 100:.1f}%")
    print(f"F1-Score  : {f1 * 100:.1f}%")
    print(f"ROC-AUC   : {roc_auc:.3f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred, target_names=["Fail (Cloud)", "Pass (Local)"]))

    # Save Trained Pipeline to disk
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"\n✅ Hybrid Polyglot Model successfully exported to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_router()