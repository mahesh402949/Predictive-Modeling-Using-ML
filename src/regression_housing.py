"""
Regression task: predict California median house values.

Models compared
----------------
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils import (
    OUTPUT_DIR,
    metrics_table,
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_residuals,
    print_section,
    regression_metrics,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    bunch = fetch_california_housing(as_frame=True)
    X: pd.DataFrame = bunch.data
    y: pd.Series = bunch.target  # median house value in $100,000s
    # Persist a sample for the notebook / EDA
    sample = X.copy()
    sample["MedHouseVal"] = y
    sample.to_csv(OUTPUT_DIR.parent / "data" / "california_housing_sample.csv", index=False)
    return X, y, list(X.columns)


def build_models() -> dict:
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def run() -> dict:
    print_section("REGRESSION — California Housing")
    X, y, feature_names = load_data()
    print(f"Samples: {len(X):,}  |  Features: {len(feature_names)}")
    print(f"Target: MedHouseVal (median house value, units of $100k)")
    print(f"Feature list: {feature_names}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")

    models = build_models()
    results: dict[str, dict[str, float]] = {}
    best_name, best_r2, best_model, best_pred = None, -np.inf, None, None

    for name, model in models.items():
        print(f"\n→ Training {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = regression_metrics(y_test, y_pred)
        results[name] = metrics
        print(
            f"   MAE={metrics['MAE']:.4f}  RMSE={metrics['RMSE']:.4f}  "
            f"R²={metrics['R2']:.4f}"
        )

        # Per-model residual / scatter plots for the tree-based & linear models
        safe = name.lower().replace(" ", "_")
        plot_actual_vs_predicted(
            y_test,
            y_pred,
            title=f"{name}: Actual vs Predicted",
            filename=f"reg_{safe}_actual_vs_pred.png",
        )
        plot_residuals(
            y_test,
            y_pred,
            title=f"{name}: Residual Analysis",
            filename=f"reg_{safe}_residuals.png",
        )

        joblib.dump(model, MODELS_DIR / f"reg_{safe}.joblib")

        if metrics["R2"] > best_r2:
            best_r2 = metrics["R2"]
            best_name = name
            best_model = model
            best_pred = y_pred

    # Feature importance for Random Forest
    rf = models["Random Forest"]
    plot_feature_importance(
        feature_names,
        rf.feature_importances_,
        title="Random Forest — Feature Importance (Housing)",
        filename="reg_rf_feature_importance.png",
    )

    table = metrics_table(results)
    print_section("Regression Model Comparison")
    print(table.to_string())
    print(f"\nBest model: {best_name}  (R² = {best_r2:.4f})")

    table.to_csv(OUTPUT_DIR / "regression_metrics.csv")
    summary = {
        "task": "regression",
        "dataset": "California Housing",
        "n_samples": int(len(X)),
        "n_features": len(feature_names),
        "features": feature_names,
        "test_size": TEST_SIZE,
        "best_model": best_name,
        "metrics": {k: {m: float(v) for m, v in mets.items()} for k, mets in results.items()},
    }
    (OUTPUT_DIR / "regression_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
