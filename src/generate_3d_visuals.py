"""
Generate professional interactive 3D visualizations for model evaluation.
Outputs self-contained HTML files (Plotly) under outputs/3d/.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "3d"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "outputs" / "models"
RANDOM_STATE = 42

# Professional palette
C_PRIMARY = "#0B3D5C"
C_ACCENT = "#1A8A7D"
C_WARM = "#D97706"
C_DANGER = "#B91C1C"
C_SOFT = "#64748B"
C_BG = "#0F172A"
C_PANEL = "#1E293B"
C_TEXT = "#E2E8F0"
C_MUTED = "#94A3B8"
C_GRID = "rgba(148,163,184,0.18)"

FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=C_TEXT)


def dark_layout(fig: go.Figure, title: str, height: int = 720, **kwargs) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=20, color=C_TEXT)),
        paper_bgcolor=C_BG,
        plot_bgcolor=C_PANEL,
        font=FONT,
        height=height,
        margin=dict(l=40, r=40, t=80, b=40),
        legend=dict(
            bgcolor="rgba(30,41,59,0.85)",
            bordercolor="rgba(148,163,184,0.25)",
            borderwidth=1,
            font=dict(size=12),
        ),
        **kwargs,
    )
    return fig


def scene_style(axis_title: str = "") -> dict:
    return dict(
        bgcolor=C_PANEL,
        xaxis=dict(
            title=dict(text="X" if not axis_title else axis_title, font=dict(size=12)),
            gridcolor=C_GRID,
            zerolinecolor="rgba(148,163,184,0.35)",
            showbackground=True,
            backgroundcolor="rgba(15,23,42,0.55)",
            color=C_MUTED,
        ),
        yaxis=dict(
            title=dict(text="Y", font=dict(size=12)),
            gridcolor=C_GRID,
            zerolinecolor="rgba(148,163,184,0.35)",
            showbackground=True,
            backgroundcolor="rgba(15,23,42,0.55)",
            color=C_MUTED,
        ),
        zaxis=dict(
            title=dict(text="Z", font=dict(size=12)),
            gridcolor=C_GRID,
            zerolinecolor="rgba(148,163,184,0.35)",
            showbackground=True,
            backgroundcolor="rgba(15,23,42,0.55)",
            color=C_MUTED,
        ),
        camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
        aspectmode="cube",
    )


# ---------------------------------------------------------------------------
# 1) 3D Regression: PCA space + predicted surface-like scatter
# ---------------------------------------------------------------------------

def viz_regression_3d() -> Path:
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = joblib.load(MODELS / "reg_random_forest.joblib")
    y_pred = model.predict(X_test)

    # Project features to 3D via PCA for visualization
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_test)
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_ * 100

    # Subsample for clarity
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(1800, len(X_test)), replace=False)
    c = coords[idx]
    actual = y_test.to_numpy()[idx]
    pred = y_pred[idx]
    residual = actual - pred
    abs_err = np.abs(residual)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Feature Space (PCA) · colored by Actual Value",
            "Feature Space (PCA) · colored by Absolute Error",
        ),
        horizontal_spacing=0.02,
    )

    fig.add_trace(
        go.Scatter3d(
            x=c[:, 0],
            y=c[:, 1],
            z=c[:, 2],
            mode="markers",
            marker=dict(
                size=3.2,
                color=actual,
                colorscale="Viridis",
                opacity=0.88,
                colorbar=dict(
                    title=dict(text="Actual<br>$100k", font=dict(size=11)),
                    x=0.46,
                    len=0.55,
                    thickness=14,
                    bgcolor="rgba(30,41,59,0.7)",
                ),
                line=dict(width=0),
            ),
            text=[
                f"Actual: {a:.2f}<br>Pred: {p:.2f}<br>Err: {e:.2f}"
                for a, p, e in zip(actual, pred, residual)
            ],
            hoverinfo="text",
            name="Actual value",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter3d(
            x=c[:, 0],
            y=c[:, 1],
            z=c[:, 2],
            mode="markers",
            marker=dict(
                size=3.2,
                color=abs_err,
                colorscale="Hot",
                opacity=0.88,
                colorbar=dict(
                    title=dict(text="|Error|", font=dict(size=11)),
                    x=1.0,
                    len=0.55,
                    thickness=14,
                    bgcolor="rgba(30,41,59,0.7)",
                ),
                line=dict(width=0),
            ),
            text=[
                f"Actual: {a:.2f}<br>Pred: {p:.2f}<br>|Err|: {e:.2f}"
                for a, p, e in zip(actual, pred, abs_err)
            ],
            hoverinfo="text",
            name="Absolute error",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    for i, scene in enumerate(["scene", "scene2"], start=1):
        fig.update_layout(
            **{
                scene: dict(
                    bgcolor=C_PANEL,
                    xaxis=dict(
                        title=f"PC1 ({var[0]:.1f}%)",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                    ),
                    yaxis=dict(
                        title=f"PC2 ({var[1]:.1f}%)",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                    ),
                    zaxis=dict(
                        title=f"PC3 ({var[2]:.1f}%)",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                    ),
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
                )
            }
        )

    dark_layout(
        fig,
        title=(
            "3D Regression Evaluation · Random Forest on California Housing<br>"
            "<sup style='color:#94A3B8'>PCA projection of test features · rotate / zoom to explore</sup>"
        ),
        height=760,
    )
    fig.update_annotations(font=dict(size=13, color=C_MUTED))

    path = OUT / "01_regression_pca_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


def viz_regression_actual_pred_3d() -> Path:
    """3D scatter: Actual × Predicted × Residual with ideal plane."""
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    model = joblib.load(MODELS / "reg_random_forest.joblib")
    y_pred = model.predict(X_test)
    y_true = y_test.to_numpy()
    resid = y_true - y_pred

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_true), size=min(2000, len(y_true)), replace=False)
    a, p, r = y_true[idx], y_pred[idx], resid[idx]

    # Ideal plane: residual = 0  =>  z=0 over (actual, predicted)
    grid = np.linspace(0.4, 5.2, 25)
    A, P = np.meshgrid(grid, grid)
    Z0 = np.zeros_like(A)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=A,
            y=P,
            z=Z0,
            opacity=0.28,
            colorscale=[[0, C_ACCENT], [1, C_ACCENT]],
            showscale=False,
            name="Ideal plane (residual = 0)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=a,
            y=p,
            z=r,
            mode="markers",
            marker=dict(
                size=3,
                color=r,
                colorscale="RdBu_r",
                cmid=0,
                opacity=0.9,
                colorbar=dict(
                    title=dict(text="Residual", font=dict(size=12)),
                    thickness=14,
                    len=0.6,
                    bgcolor="rgba(30,41,59,0.7)",
                ),
                line=dict(width=0),
            ),
            text=[f"Actual {x:.2f}<br>Pred {y:.2f}<br>Residual {z:.2f}" for x, y, z in zip(a, p, r)],
            hoverinfo="text",
            name="Test predictions",
        )
    )

    # Perfect-prediction line projected at residual=0: actual=predicted
    line = np.linspace(0.5, 5.0, 40)
    fig.add_trace(
        go.Scatter3d(
            x=line,
            y=line,
            z=np.zeros_like(line),
            mode="lines",
            line=dict(color="#FBBF24", width=6),
            name="Perfect prediction line",
        )
    )

    fig.update_layout(
        scene=dict(
            bgcolor=C_PANEL,
            xaxis=dict(
                title="Actual ($100k)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            yaxis=dict(
                title="Predicted ($100k)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            zaxis=dict(
                title="Residual (Actual − Pred)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            camera=dict(eye=dict(x=1.6, y=-1.4, z=0.95)),
        )
    )
    dark_layout(
        fig,
        title=(
            "3D Residual Landscape · Random Forest<br>"
            "<sup style='color:#94A3B8'>Points on the teal plane = zero error · gold line = perfect prediction</sup>"
        ),
        height=780,
    )

    path = OUT / "02_regression_residual_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


# ---------------------------------------------------------------------------
# 2) 3D Classification: PCA decision space
# ---------------------------------------------------------------------------

def viz_classification_3d() -> Path:
    cancer = load_breast_cancer(as_frame=True)
    X, y = cancer.data, cancer.target
    names = list(cancer.target_names)  # malignant, benign
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(MODELS / "clf_logistic_regression.joblib")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_test)
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_ * 100

    correct = y_pred == y_test.to_numpy()
    y_np = y_test.to_numpy()

    fig = go.Figure()

    # Correct malignant
    m = (y_np == 0) & correct
    fig.add_trace(
        go.Scatter3d(
            x=coords[m, 0],
            y=coords[m, 1],
            z=coords[m, 2],
            mode="markers",
            marker=dict(size=5, color=C_DANGER, opacity=0.9, symbol="circle", line=dict(width=0)),
            name="Malignant · correct",
            text=[f"P(benign)={p:.3f}" for p in y_prob[m]],
            hovertemplate="Malignant (correct)<br>%{text}<extra></extra>",
        )
    )
    # Correct benign
    m = (y_np == 1) & correct
    fig.add_trace(
        go.Scatter3d(
            x=coords[m, 0],
            y=coords[m, 1],
            z=coords[m, 2],
            mode="markers",
            marker=dict(size=5, color=C_ACCENT, opacity=0.9, symbol="circle", line=dict(width=0)),
            name="Benign · correct",
            text=[f"P(benign)={p:.3f}" for p in y_prob[m]],
            hovertemplate="Benign (correct)<br>%{text}<extra></extra>",
        )
    )
    # Misclassified
    m = ~correct
    if m.any():
        fig.add_trace(
            go.Scatter3d(
                x=coords[m, 0],
                y=coords[m, 1],
                z=coords[m, 2],
                mode="markers",
                marker=dict(
                    size=8,
                    color=C_WARM,
                    opacity=1.0,
                    symbol="diamond",
                    line=dict(width=1, color="#FFF7ED"),
                ),
                name="Misclassified",
                text=[
                    f"True: {names[t]} · Pred: {names[p]} · P(benign)={pr:.3f}"
                    for t, p, pr in zip(y_np[m], y_pred[m], y_prob[m])
                ],
                hovertemplate="%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        scene=dict(
            bgcolor=C_PANEL,
            xaxis=dict(
                title=f"PC1 ({var[0]:.1f}%)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            yaxis=dict(
                title=f"PC2 ({var[1]:.1f}%)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            zaxis=dict(
                title=f"PC3 ({var[2]:.1f}%)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.05)),
        )
    )
    dark_layout(
        fig,
        title=(
            "3D Classification Space · Logistic Regression on Breast Cancer<br>"
            "<sup style='color:#94A3B8'>PCA of 30 features · diamonds mark misclassifications</sup>"
        ),
        height=780,
    )

    path = OUT / "03_classification_pca_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


def viz_probability_surface_3d() -> Path:
    """3D mesh of predicted probability over first two PCs + class points."""
    cancer = load_breast_cancer(as_frame=True)
    X, y = cancer.data, cancer.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    model = joblib.load(MODELS / "clf_logistic_regression.joblib")

    # PCA on full scaled X for a consistent plane, then map grid back approx
    # via inverse PCA + inverse scale is imperfect for non-linear; instead:
    # train a light surrogate on PCA coords of train set for surface viz only.
    from sklearn.linear_model import LogisticRegression as LR

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    tr2 = pca.fit_transform(Xtr_s)
    te2 = pca.transform(Xte_s)
    var = pca.explained_variance_ratio_ * 100

    # Surrogate for smooth probability surface in PC space (viz only)
    surf_model = LR(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    surf_model.fit(tr2, y_train)

    # True model probs on test (for point color)
    true_prob = model.predict_proba(X_test)[:, 1]

    # Grid surface
    pad = 0.8
    x_min, x_max = te2[:, 0].min() - pad, te2[:, 0].max() + pad
    y_min, y_max = te2[:, 1].min() - pad, te2[:, 1].max() + pad
    gx = np.linspace(x_min, x_max, 60)
    gy = np.linspace(y_min, y_max, 60)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.c_[GX.ravel(), GY.ravel()]
    GZ = surf_model.predict_proba(grid)[:, 1].reshape(GX.shape)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=GX,
            y=GY,
            z=GZ,
            colorscale="Tealrose",
            opacity=0.78,
            colorbar=dict(
                title=dict(text="P(benign)", font=dict(size=12)),
                thickness=14,
                len=0.55,
                bgcolor="rgba(30,41,59,0.7)",
            ),
            name="Probability surface",
            hovertemplate="PC1=%{x:.2f}<br>PC2=%{y:.2f}<br>P(benign)=%{z:.3f}<extra></extra>",
        )
    )
    # Decision threshold plane at z=0.5
    fig.add_trace(
        go.Surface(
            x=GX,
            y=GY,
            z=np.full_like(GZ, 0.5),
            opacity=0.18,
            colorscale=[[0, "#FBBF24"], [1, "#FBBF24"]],
            showscale=False,
            name="Threshold 0.5",
            hoverinfo="skip",
        )
    )

    y_np = y_test.to_numpy()
    for label, color, name in [
        (0, C_DANGER, "Malignant (true)"),
        (1, "#38BDF8", "Benign (true)"),
    ]:
        m = y_np == label
        fig.add_trace(
            go.Scatter3d(
                x=te2[m, 0],
                y=te2[m, 1],
                z=true_prob[m],
                mode="markers",
                marker=dict(size=5, color=color, opacity=0.95, line=dict(width=0.5, color="white")),
                name=name,
                hovertemplate=f"{name}<br>P(benign)=%{{z:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(
        scene=dict(
            bgcolor=C_PANEL,
            xaxis=dict(
                title=f"PC1 ({var[0]:.1f}%)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            yaxis=dict(
                title=f"PC2 ({var[1]:.1f}%)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            zaxis=dict(
                title="Predicted P(benign)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
                range=[0, 1],
            ),
            camera=dict(eye=dict(x=1.5, y=-1.55, z=1.05)),
        )
    )
    dark_layout(
        fig,
        title=(
            "3D Probability Surface · Decision Landscape<br>"
            "<sup style='color:#94A3B8'>Surface = model confidence over PCA plane · gold sheet = 0.5 threshold</sup>"
        ),
        height=800,
    )

    path = OUT / "04_classification_probability_surface_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


# ---------------------------------------------------------------------------
# 3) 3D Model comparison bars
# ---------------------------------------------------------------------------

def viz_metrics_3d_bars() -> Path:
    reg = json.loads((ROOT / "outputs" / "regression_summary.json").read_text())
    clf = json.loads((ROOT / "outputs" / "classification_summary.json").read_text())

    # Regression metrics as 3D grouped bars via scatter3d + mesh lines
    reg_models = list(reg["metrics"].keys())
    reg_metric_names = ["MAE", "RMSE", "R2"]
    # Invert MAE/RMSE for visual "higher is better" companion chart using
    # normalized scores later; for raw, plot multi-axis style.

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Regression Metrics (3D Profile)",
            "Classification Metrics (3D Profile)",
        ),
        horizontal_spacing=0.04,
    )

    colors_reg = [C_SOFT, C_WARM, C_ACCENT]
    for i, mname in enumerate(reg_models):
        mets = reg["metrics"][mname]
        # Use inverted error for visual height of quality on MAE/RMSE, keep R2
        vals = [1 / (1 + mets["MAE"]), 1 / (1 + mets["RMSE"]), mets["R2"]]
        xs = [0, 1, 2]
        ys = [i, i, i]
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=vals,
                mode="lines+markers",
                line=dict(color=colors_reg[i], width=8),
                marker=dict(size=8, color=colors_reg[i]),
                name=mname,
                legendgroup=mname,
                hovertemplate=mname
                + "<br>%{text}<extra></extra>",
                text=[
                    f"MAE={mets['MAE']:.4f} (score {vals[0]:.3f})",
                    f"RMSE={mets['RMSE']:.4f} (score {vals[1]:.3f})",
                    f"R²={mets['R2']:.4f}",
                ],
            ),
            row=1,
            col=1,
        )
        # Stems
        for xi, zi, lab in zip(xs, vals, ["MAE↓", "RMSE↓", "R²"]):
            fig.add_trace(
                go.Scatter3d(
                    x=[xi, xi],
                    y=[i, i],
                    z=[0, zi],
                    mode="lines",
                    line=dict(color=colors_reg[i], width=3),
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=mname,
                ),
                row=1,
                col=1,
            )

    colors_clf = [C_ACCENT, C_SOFT, C_WARM]
    clf_models = list(clf["metrics"].keys())
    clf_metric_names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    for i, mname in enumerate(clf_models):
        mets = clf["metrics"][mname]
        vals = [mets[k] for k in clf_metric_names]
        xs = list(range(len(clf_metric_names)))
        ys = [i] * len(xs)
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=vals,
                mode="lines+markers",
                line=dict(color=colors_clf[i], width=8),
                marker=dict(size=7, color=colors_clf[i]),
                name=mname,
                legendgroup="c" + mname,
                hovertemplate=mname + "<br>%{text}<extra></extra>",
                text=[f"{k}={v:.4f}" for k, v in zip(clf_metric_names, vals)],
            ),
            row=1,
            col=2,
        )
        for xi, zi in zip(xs, vals):
            fig.add_trace(
                go.Scatter3d(
                    x=[xi, xi],
                    y=[i, i],
                    z=[0.85, zi],  # zoom on high-performance region
                    mode="lines",
                    line=dict(color=colors_clf[i], width=3),
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup="c" + mname,
                ),
                row=1,
                col=2,
            )

    fig.update_layout(
        scene=dict(
            bgcolor=C_PANEL,
            xaxis=dict(
                title="Metric",
                tickvals=[0, 1, 2],
                ticktext=["1/(1+MAE)", "1/(1+RMSE)", "R²"],
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            yaxis=dict(
                title="Model",
                tickvals=list(range(len(reg_models))),
                ticktext=reg_models,
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            zaxis=dict(
                title="Score (higher better)",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
                range=[0, 1],
            ),
            camera=dict(eye=dict(x=1.7, y=1.5, z=1.0)),
        ),
        scene2=dict(
            bgcolor=C_PANEL,
            xaxis=dict(
                title="Metric",
                tickvals=list(range(len(clf_metric_names))),
                ticktext=clf_metric_names,
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            yaxis=dict(
                title="Model",
                tickvals=list(range(len(clf_models))),
                ticktext=clf_models,
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
            ),
            zaxis=dict(
                title="Score",
                gridcolor=C_GRID,
                backgroundcolor="rgba(15,23,42,0.55)",
                showbackground=True,
                color=C_MUTED,
                range=[0.90, 1.0],
            ),
            camera=dict(eye=dict(x=1.7, y=1.5, z=1.0)),
        ),
    )
    dark_layout(
        fig,
        title=(
            "3D Model Comparison Profiles<br>"
            "<sup style='color:#94A3B8'>Higher z = better · regression errors mapped via 1/(1+error)</sup>"
        ),
        height=760,
    )
    fig.update_annotations(font=dict(size=13, color=C_MUTED))

    path = OUT / "05_model_comparison_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


def viz_feature_importance_3d() -> Path:
    """3D radar-like / mesh of top features for RF models."""
    housing = fetch_california_housing(as_frame=True)
    cancer = load_breast_cancer(as_frame=True)
    rf_reg = joblib.load(MODELS / "reg_random_forest.joblib")
    rf_clf = joblib.load(MODELS / "clf_random_forest.joblib")

    reg_imp = pd.Series(rf_reg.feature_importances_, index=housing.feature_names).sort_values(
        ascending=False
    )
    clf_imp = pd.Series(rf_clf.feature_importances_, index=cancer.feature_names).sort_values(
        ascending=False
    ).head(12)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Housing · RF Feature Importance",
            "Cancer · RF Feature Importance (Top 12)",
        ),
    )

    # Housing as 3D lollipops arranged on a circle
    def radial_lollipops(importances: pd.Series, colorscale_vals, row, col, legendgroup):
        n = len(importances)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii = importances.values
        # Place base on unit circle, height = importance
        x = np.cos(angles)
        y = np.sin(angles)
        z = radii
        labels = list(importances.index)

        # Circle base
        th = np.linspace(0, 2 * np.pi, 120)
        fig.add_trace(
            go.Scatter3d(
                x=np.cos(th),
                y=np.sin(th),
                z=np.zeros_like(th),
                mode="lines",
                line=dict(color="rgba(148,163,184,0.35)", width=3),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
        for i in range(n):
            fig.add_trace(
                go.Scatter3d(
                    x=[x[i], x[i]],
                    y=[y[i], y[i]],
                    z=[0, z[i]],
                    mode="lines",
                    line=dict(color=colorscale_vals[i], width=6),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers+text",
                marker=dict(
                    size=10,
                    color=radii,
                    colorscale="Viridis",
                    opacity=0.95,
                    line=dict(width=1, color="white"),
                    colorbar=dict(
                        title="Importance",
                        thickness=12,
                        len=0.45,
                        x=0.45 if col == 1 else 1.0,
                        bgcolor="rgba(30,41,59,0.7)",
                    )
                    if col == 1
                    else dict(
                        title="Importance",
                        thickness=12,
                        len=0.45,
                        x=1.0,
                        bgcolor="rgba(30,41,59,0.7)",
                    ),
                ),
                text=[f"{lab}<br>{val:.3f}" for lab, val in zip(labels, radii)],
                textposition="top center",
                textfont=dict(size=9, color=C_MUTED),
                hovertemplate="%{text}<extra></extra>",
                name="Features",
                showlegend=False,
            ),
            row=row,
            col=col,
        )

    # Color placeholders not used as list colors — marker colorscale handles it
    radial_lollipops(reg_imp, ["#2DD4BF"] * len(reg_imp), 1, 1, "reg")
    radial_lollipops(clf_imp, ["#F59E0B"] * len(clf_imp), 1, 2, "clf")

    for scene in ["scene", "scene2"]:
        fig.update_layout(
            **{
                scene: dict(
                    bgcolor=C_PANEL,
                    xaxis=dict(
                        title="cos θ",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                        showticklabels=False,
                    ),
                    yaxis=dict(
                        title="sin θ",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                        showticklabels=False,
                    ),
                    zaxis=dict(
                        title="Importance",
                        gridcolor=C_GRID,
                        backgroundcolor="rgba(15,23,42,0.55)",
                        showbackground=True,
                        color=C_MUTED,
                    ),
                    camera=dict(eye=dict(x=1.4, y=1.4, z=1.2)),
                )
            }
        )

    dark_layout(
        fig,
        title=(
            "3D Feature Importance Rings · Random Forest<br>"
            "<sup style='color:#94A3B8'>Height = importance · hover for feature names</sup>"
        ),
        height=760,
    )
    fig.update_annotations(font=dict(size=13, color=C_MUTED))

    path = OUT / "06_feature_importance_3d.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config={"displaylogo": False})
    return path


def main() -> None:
    print("Generating professional 3D evaluation visuals...")
    paths = [
        viz_regression_3d(),
        viz_regression_actual_pred_3d(),
        viz_classification_3d(),
        viz_probability_surface_3d(),
        viz_metrics_3d_bars(),
        viz_feature_importance_3d(),
    ]
    print("\nWritten:")
    for p in paths:
        print(f"  • {p}")


if __name__ == "__main__":
    main()
