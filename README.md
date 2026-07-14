# Predictive Modeling Using Machine Learning

A complete **supervised learning** project that trains, evaluates, and visualizes models for both **regression** and **classification**.

| Track | Dataset | Goal | Algorithms |
|-------|---------|------|------------|
| Regression | [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | Predict median house value | Linear Regression, Decision Tree, Random Forest |
| Classification | [Breast Cancer Wisconsin](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) | Malignant vs benign diagnosis | Logistic Regression, Decision Tree, Random Forest |

---

## Key Features

- Train / test splits with stratified sampling for classification
- Pipelines with `StandardScaler` for linear models
- Metrics: MAE, RMSE, R² (regression) · Accuracy, Precision, Recall, F1, ROC-AUC (classification)
- Visualizations: actual-vs-predicted, residual plots, confusion matrices, ROC curves, feature importance
- Saved model artifacts (`.joblib`) and a small inference CLI

---

## Project Layout

```
predictive-modeling/
├── README.md
├── requirements.txt
├── data/                         # CSV samples written on first run
├── notebooks/
│   └── predictive_modeling.ipynb # Step-by-step walkthrough
├── outputs/                      # Metrics, plots, summaries, models/
└── src/
    ├── utils.py                  # Shared metrics & plotting helpers
    ├── regression_housing.py     # Housing regression pipeline
    ├── classification_cancer.py  # Cancer classification pipeline
    ├── run_all.py                # Train everything end-to-end
    └── predict.py                # Inference CLI
```

---

## Quick Start

```bash
# 1. Install dependencies (from the project root)
pip install -r requirements.txt

# 2. Train both tasks and generate all plots / metrics
cd src
python run_all.py

# 3. (Optional) Interactive walkthrough
jupyter notebook ../notebooks/predictive_modeling.ipynb
```

### Example inference

```bash
# Regression — predict median house value ($100k units)
python predict.py --task regression --model random_forest \
  --features 8.3252 41.0 6.9841 1.0238 322.0 2.5556 37.88 -122.23

# Classification — needs all 30 features; easiest via CSV
python predict.py --task classification --model random_forest \
  --csv-row ../data/breast_cancer_sample.csv
```

---

## Model Evaluation Cheat-Sheet

### Regression

| Metric | What it measures |
|--------|------------------|
| **MAE** | Average absolute error (same units as target) |
| **RMSE** | Penalizes large errors more than MAE |
| **R²** | Fraction of variance explained (1.0 = perfect) |

### Classification

| Metric | What it measures |
|--------|------------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted positives, how many are true |
| **Recall** | Of actual positives, how many we catch |
| **F1** | Harmonic mean of precision & recall |
| **ROC-AUC** | Ranking quality across all thresholds |

---

## Expected Learning Outcomes

- Build end-to-end supervised pipelines (data → train → evaluate → deploy)
- Choose metrics that match the problem type
- Read residual plots, confusion matrices, and ROC curves
- Compare linear baselines against tree ensembles
- Export models and run offline predictions

---

## License

Educational / demo use. Datasets are provided by scikit-learn under their respective terms.
