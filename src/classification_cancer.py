"""
Classification task: predict breast-cancer diagnosis (malignant vs benign).

Models compared
----------------
1. Logistic Regression  (linear baseline)
2. Decision Tree Classifier
3. Random Forest Classifier
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils import (
    OUTPUT_DIR,
    classification_metrics,
    metrics_table,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curves,
    print_section,
)

RANDOM_STATE = 42
TEST_SIZE = 0.25
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    bunch = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = bunch.data
    y: pd.Series = bunch.target  # 0 = malignant, 1 = benign
    target_names = list(bunch.target_names)  # ['malignant', 'benign']
    # Save sample for EDA / notebook
    sample = X.copy()
    sample["diagnosis"] = y.map({0: "malignant", 1: "benign"})
    sample.to_csv(OUTPUT_DIR.parent / "data" / "breast_cancer_sample.csv", index=False)
    return X, y, list(X.columns), target_names


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def _predict_proba_positive(model, X) -> np.ndarray:
    """Return P(class=1) for binary classifiers / pipelines."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # Fallback via decision_function if ever needed
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def run() -> dict:
    print_section("CLASSIFICATION — Breast Cancer Diagnosis")
    X, y, feature_names, target_names = load_data()
    # Map for human-readable labels (sklearn target: 0=malignant, 1=benign)
    labels = target_names  # ['malignant', 'benign']
    print(f"Samples: {len(X):,}  |  Features: {len(feature_names)}")
    print(f"Classes: {dict(zip(range(len(labels)), labels))}")
    print(f"Class balance:\n{y.value_counts().rename({0: 'malignant', 1: 'benign'})}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")

    models = build_models()
    results: dict[str, dict[str, float]] = {}
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    best_name, best_auc, best_model = None, -np.inf, None

    for name, model in models.items():
        print(f"\n→ Training {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = _predict_proba_positive(model, X_test)
        metrics = classification_metrics(y_test, y_pred, y_prob)
        results[name] = metrics
        print(
            f"   Acc={metrics['Accuracy']:.4f}  Prec={metrics['Precision']:.4f}  "
            f"Rec={metrics['Recall']:.4f}  F1={metrics['F1']:.4f}  "
            f"AUC={metrics['ROC-AUC']:.4f}"
        )

        safe = name.lower().replace(" ", "_")
        plot_confusion_matrix(
            y_test,
            y_pred,
            labels=labels,
            title=f"{name}: Confusion Matrix",
            filename=f"clf_{safe}_confusion.png",
        )
        roc_data.append((name, y_test.to_numpy(), y_prob, metrics["ROC-AUC"]))
        joblib.dump(model, MODELS_DIR / f"clf_{safe}.joblib")

        if metrics["ROC-AUC"] > best_auc:
            best_auc = metrics["ROC-AUC"]
            best_name = name
            best_model = model

    plot_roc_curves(
        roc_data,
        title="ROC Curves — Breast Cancer Classification",
        filename="clf_roc_curves.png",
    )

    # Feature importance from Random Forest
    rf = models["Random Forest"]
    plot_feature_importance(
        feature_names,
        rf.feature_importances_,
        title="Random Forest — Feature Importance (Cancer)",
        filename="clf_rf_feature_importance.png",
        top_n=15,
    )

    table = metrics_table(results)
    print_section("Classification Model Comparison")
    print(table.to_string())
    print(f"\nBest model: {best_name}  (ROC-AUC = {best_auc:.4f})")

    table.to_csv(OUTPUT_DIR / "classification_metrics.csv")
    summary = {
        "task": "classification",
        "dataset": "Breast Cancer Wisconsin",
        "n_samples": int(len(X)),
        "n_features": len(feature_names),
        "classes": labels,
        "test_size": TEST_SIZE,
        "best_model": best_name,
        "metrics": {k: {m: float(v) for m, v in mets.items()} for k, mets in results.items()},
    }
    (OUTPUT_DIR / "classification_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
