"""
Simple inference CLI for the trained models.

Examples
--------
# Regression — California housing
python predict.py --task regression --model random_forest \\
    --features 8.3252 41.0 6.9841 1.0238 322.0 2.5556 37.88 -122.23

# Classification — breast cancer (30 features; pass a CSV row)
python predict.py --task classification --model random_forest --csv-row path/to/row.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "outputs" / "models"

REG_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# Order matches sklearn.datasets.load_breast_cancer feature names
CLF_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

MODEL_FILES = {
    ("regression", "linear_regression"): "reg_linear_regression.joblib",
    ("regression", "decision_tree"): "reg_decision_tree.joblib",
    ("regression", "random_forest"): "reg_random_forest.joblib",
    ("classification", "logistic_regression"): "clf_logistic_regression.joblib",
    ("classification", "decision_tree"): "clf_decision_tree.joblib",
    ("classification", "random_forest"): "clf_random_forest.joblib",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference with a trained model.")
    p.add_argument("--task", choices=["regression", "classification"], required=True)
    p.add_argument(
        "--model",
        choices=[
            "linear_regression",
            "logistic_regression",
            "decision_tree",
            "random_forest",
        ],
        required=True,
    )
    p.add_argument(
        "--features",
        nargs="+",
        type=float,
        help="Space-separated feature values in the dataset's native order.",
    )
    p.add_argument(
        "--csv-row",
        type=str,
        help="Path to a single-row CSV with named feature columns.",
    )
    return p.parse_args()


def load_model(task: str, model_key: str):
    key = (task, model_key)
    if key not in MODEL_FILES:
        raise SystemExit(f"No artifact for task={task}, model={model_key}")
    path = MODELS_DIR / MODEL_FILES[key]
    if not path.exists():
        raise SystemExit(f"Model file missing: {path}\nRun `python run_all.py` first.")
    return joblib.load(path)


def build_frame(task: str, args: argparse.Namespace) -> pd.DataFrame:
    cols = REG_FEATURES if task == "regression" else CLF_FEATURES
    if args.csv_row:
        df = pd.read_csv(args.csv_row)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise SystemExit(f"CSV missing columns: {missing}")
        return df[cols]
    if not args.features:
        raise SystemExit("Provide --features or --csv-row")
    if len(args.features) != len(cols):
        raise SystemExit(
            f"Expected {len(cols)} features for {task}, got {len(args.features)}"
        )
    return pd.DataFrame([args.features], columns=cols)


def main() -> None:
    args = parse_args()
    model = load_model(args.task, args.model)
    X = build_frame(args.task, args)

    if args.task == "regression":
        pred = model.predict(X)
        out = {
            "task": "regression",
            "model": args.model,
            "prediction_MedHouseVal_100k": float(pred[0]),
            "prediction_USD_approx": float(pred[0] * 100_000),
        }
    else:
        pred = model.predict(X)
        proba = model.predict_proba(X)[0]
        label = "benign" if int(pred[0]) == 1 else "malignant"
        out = {
            "task": "classification",
            "model": args.model,
            "prediction": label,
            "probability_malignant": float(proba[0]),
            "probability_benign": float(proba[1]),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
