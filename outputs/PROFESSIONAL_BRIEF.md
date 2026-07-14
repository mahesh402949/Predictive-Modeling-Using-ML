# Predictive Modeling Using Machine Learning
### Professional Technical Briefing

---

## 1. Executive Summary

This engagement delivers a complete **supervised learning** solution for two outcome types:

| Track | Dataset | Business Question | Selected Model | Headline Metric |
|-------|---------|-------------------|----------------|-----------------|
| **Regression** | California Housing (n=20,640) | What is the median house value of a district? | **Random Forest** | **R² = 0.799** |
| **Classification** | Breast Cancer Wisconsin (n=569) | Is the tumor malignant or benign? | **Logistic Regression** | **ROC-AUC = 0.998** |

Six algorithms were trained under a controlled train/test protocol. Performance was validated with task-appropriate metrics and communicated through **interactive 3D model visualizations**.

---

## 2. Objectives

1. Apply core supervised algorithms: Linear / Logistic Regression, Decision Trees, Random Forest.
2. Train and test models rigorously; report accuracy and related metrics on held-out data.
3. Visualize model behavior with confusion matrices, ROC curves, residual analysis, and **3D diagnostic scenes**.
4. Build reusable artifacts (saved models, inference CLI, professional briefing).

**Expected outcome:** practical experience in supervised learning and model evaluation.

---

## 3. Methodology

```
Data → Exploratory checks → Train/Test split → Model fit
     → Metric evaluation → Visual diagnostics (2D + 3D) → Model selection → Inference package
```

| Step | Regression | Classification |
|------|------------|----------------|
| Split | 80% / 20% | 75% / 25% stratified |
| Scaling | `StandardScaler` for linear model | `StandardScaler` for logistic model |
| Trees | Depth & leaf constraints to limit overfit | Class-weighted trees / RF |
| Persistence | `.joblib` under `outputs/models/` | `.joblib` under `outputs/models/` |

---

## 4. Regression Results — California Housing

**Target:** Median house value (units of $100,000)  
**Features (8):** MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Decision |
|-------|------:|-------:|-----:|----------|
| Linear Regression | 0.5332 | 0.7456 | 0.5758 | Baseline |
| Decision Tree | 0.4177 | 0.6126 | 0.7137 | Improved |
| **Random Forest** | **0.3327** | **0.5135** | **0.7987** | **Selected** |

### Interpretation
- Random Forest explains ~80% of out-of-sample variance — a **+39% relative R² lift** over the linear baseline.
- Dominant drivers: **median income** and **geographic coordinates** (see feature-importance ring).
- Residual 3D landscape shows larger absolute errors at high-value districts (common valuation heteroscedasticity).

---

## 5. Classification Results — Breast Cancer Diagnosis

**Target:** malignant (0) vs benign (1)  
**Features:** 30 numeric cell-nucleus measurements

| Model | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | ROC-AUC ↑ | Decision |
|-------|-----------:|------------:|---------:|-----:|----------:|----------|
| **Logistic Regression** | **0.9650** | **0.9885** | 0.9556 | **0.9718** | **0.9977** | **Selected** |
| Decision Tree | 0.9231 | 0.9647 | 0.9111 | 0.9371 | 0.9426 | Weakest |
| Random Forest | 0.9580 | 0.9667 | **0.9667** | 0.9667 | 0.9952 | Strong runner-up |

### Interpretation
- After standardization, the feature space is highly linearly separable — logistic regression is both **accurate and interpretable**.
- ROC-AUC ≈ 0.998 indicates excellent ranking of risk scores across thresholds.
- Confusion matrices quantify false negatives (missed malignancies) vs false positives — critical for clinical cost trade-offs.

---

## 6. Interactive 3D Model Gallery

All scenes are interactive HTML (Plotly): **rotate, zoom, hover**.

| # | File | Purpose |
|---|------|---------|
| 01 | `outputs/3d/01_regression_pca_3d.html` | PCA feature space colored by actual value & absolute error |
| 02 | `outputs/3d/02_regression_residual_3d.html` | Actual × Predicted × Residual with ideal zero-error plane |
| 03 | `outputs/3d/03_classification_pca_3d.html` | Class clusters in 3D PCA; diamonds = misclassifications |
| 04 | `outputs/3d/04_classification_probability_surface_3d.html` | Probability surface + 0.5 decision threshold sheet |
| 05 | `outputs/3d/05_model_comparison_3d.html` | 3D metric profiles across models |
| 06 | `outputs/3d/06_feature_importance_3d.html` | Radial importance rings for both Random Forests |

**Master briefing (embeds all 3D scenes):**  
`outputs/Professional_Presentation.html`

---

## 7. Classic 2D Evaluation Assets

Also available under `outputs/`:

- Actual-vs-predicted & residual plots (each regressor)
- Confusion matrices (each classifier)
- Combined ROC curves
- Feature-importance bar charts
- CSV / JSON metric summaries

---

## 8. How to Run

```bash
cd predictive-modeling
pip install -r requirements.txt

cd src
python run_all.py               # train + 2D plots + metrics
python generate_3d_visuals.py   # interactive 3D HTML models

# Inference
python predict.py --task regression --model random_forest \
  --features 8.3252 41.0 6.9841 1.0238 322.0 2.5556 37.88 -122.23

python predict.py --task classification --model logistic_regression \
  --csv-row ../data/breast_cancer_sample.csv
```

Open the professional presentation in a browser:

```
outputs/Professional_Presentation.html
```

---

## 9. Learning Outcomes Achieved

| Competency | Evidence in this project |
|------------|--------------------------|
| Supervised learning problem framing | Separate regression & classification tracks |
| Algorithm application | Linear/Logistic, Decision Tree, Random Forest |
| Train/test evaluation | Held-out metrics only; stratified split for classification |
| Metric literacy | MAE/RMSE/R² and Accuracy/Precision/Recall/F1/AUC |
| Visual model assessment | Confusion matrices, ROC, residuals, **3D diagnostics** |
| Model selection discipline | Baseline vs ensemble comparison with clear rationale |
| Reproducible delivery | Scripts, saved models, CLI, notebook, professional briefing |

---

## 10. Recommended Next Steps

1. Hyperparameter search (`RandomizedSearchCV`) with cross-validation  
2. Probability calibration for clinical decision thresholds  
3. Gradient boosting (HistGradientBoosting / XGBoost) as an additional challenger  
4. Spatial cross-validation for housing (geography leakage control)  
5. Model card / fairness review for diagnostic deployment contexts  

---

*Document version: professional portfolio deliverable · Supervised Learning & Model Evaluation*
