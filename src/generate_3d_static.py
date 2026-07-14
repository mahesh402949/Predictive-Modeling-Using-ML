"""
Generate professional STATIC 3D model evaluation figures (PNG)
and a single self-contained presentation that works offline
in sandboxed previews (no nested iframes, no external CDN).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT3D = ROOT / "outputs" / "3d"
OUT3D.mkdir(parents=True, exist_ok=True)
IMG = OUT3D / "images"
IMG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "outputs" / "models"
RANDOM_STATE = 42

# Professional dark theme
BG = "#0F172A"
PANEL = "#1E293B"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
TEAL = "#2DD4BF"
ROSE = "#FB7185"
AMBER = "#FBBF24"
SKY = "#38BDF8"
GRID = "#334155"


def style_ax3d(ax, title: str) -> None:
    ax.set_facecolor(PANEL)
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    ax.xaxis.pane.set_facecolor((0.07, 0.10, 0.16, 0.95))
    ax.yaxis.pane.set_facecolor((0.07, 0.10, 0.16, 0.95))
    ax.zaxis.pane.set_facecolor((0.07, 0.10, 0.16, 0.95))
    ax.xaxis.pane.set_edgecolor(GRID)
    ax.yaxis.pane.set_edgecolor(GRID)
    ax.zaxis.pane.set_edgecolor(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.zaxis.label.set_color(MUTED)
    ax.set_title(title, color=TEXT, fontsize=12, pad=12)
    try:
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.4, alpha=0.5)
    except Exception:
        pass


def save_fig(fig: plt.Figure, name: str) -> Path:
    path = IMG / name
    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
        facecolor=BG,
        edgecolor="none",
    )
    plt.close(fig)
    print(f"  saved {path.name}")
    return path


# ---------------------------------------------------------------------------
# 1. Regression PCA 3D
# ---------------------------------------------------------------------------

def fig_regression_pca() -> Path:
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    model = joblib.load(MODELS / "reg_random_forest.joblib")
    y_pred = model.predict(X_test)

    Xs = StandardScaler().fit_transform(X_test)
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    c = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_ * 100

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(1500, len(X_test)), replace=False)
    actual = y_test.to_numpy()[idx]
    pred = y_pred[idx]
    abs_err = np.abs(actual - pred)
    coords = c[idx]

    fig = plt.figure(figsize=(14, 6.2), facecolor=BG)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    style_ax3d(ax1, "PCA Space · colored by Actual Value")
    style_ax3d(ax2, "PCA Space · colored by Absolute Error")

    sc1 = ax1.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=actual, cmap="viridis", s=12, alpha=0.85, linewidths=0,
    )
    sc2 = ax2.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=abs_err, cmap="hot", s=12, alpha=0.85, linewidths=0,
    )
    for ax in (ax1, ax2):
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
        ax.set_zlabel(f"PC3 ({var[2]:.1f}%)")
        ax.view_init(elev=18, azim=42)

    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.55, pad=0.08)
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.55, pad=0.08)
    for cb, lab in ((cb1, "Actual ($100k)"), (cb2, "|Error|")):
        cb.set_label(lab, color=MUTED, fontsize=9)
        cb.ax.yaxis.set_tick_params(color=MUTED)
        plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=MUTED)

    fig.suptitle(
        "3D Regression Evaluation · Random Forest (California Housing)",
        color=TEXT, fontsize=14, y=0.98,
    )
    fig.tight_layout()
    return save_fig(fig, "01_regression_pca_3d.png")


# ---------------------------------------------------------------------------
# 2. Residual landscape 3D
# ---------------------------------------------------------------------------

def fig_residual_landscape() -> Path:
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    model = joblib.load(MODELS / "reg_random_forest.joblib")
    y_pred = model.predict(X_test)
    y_true = y_test.to_numpy()
    resid = y_true - y_pred

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_true), size=min(1600, len(y_true)), replace=False)
    a, p, r = y_true[idx], y_pred[idx], resid[idx]

    fig = plt.figure(figsize=(10, 7.5), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_ax3d(ax, "Actual × Predicted × Residual · ideal plane at z = 0")

    # Ideal plane
    grid = np.linspace(0.5, 5.0, 20)
    A, P = np.meshgrid(grid, grid)
    ax.plot_surface(A, P, np.zeros_like(A), alpha=0.22, color=TEAL, linewidth=0, antialiased=True)

    # Perfect prediction line
    line = np.linspace(0.5, 5.0, 50)
    ax.plot(line, line, np.zeros_like(line), color=AMBER, linewidth=2.5, label="Perfect prediction")

    sc = ax.scatter(a, p, r, c=r, cmap="RdBu_r", s=10, alpha=0.85, linewidths=0, vmin=-2, vmax=2)
    ax.set_xlabel("Actual ($100k)")
    ax.set_ylabel("Predicted ($100k)")
    ax.set_zlabel("Residual")
    ax.view_init(elev=22, azim=-55)
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.08)
    cb.set_label("Residual", color=MUTED, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=MUTED)
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=MUTED)

    fig.suptitle(
        "3D Residual Landscape · Random Forest",
        color=TEXT, fontsize=14, y=0.98,
    )
    fig.tight_layout()
    return save_fig(fig, "02_regression_residual_3d.png")


# ---------------------------------------------------------------------------
# 3. Classification PCA 3D
# ---------------------------------------------------------------------------

def fig_classification_pca() -> Path:
    cancer = load_breast_cancer(as_frame=True)
    X, y = cancer.data, cancer.target
    names = list(cancer.target_names)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    model = joblib.load(MODELS / "clf_logistic_regression.joblib")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    Xs = StandardScaler().fit_transform(X_test)
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_ * 100

    y_np = y_test.to_numpy()
    correct = y_pred == y_np

    fig = plt.figure(figsize=(10, 7.5), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_ax3d(ax, "PCA Decision Space · diamonds = misclassified")

    m = (y_np == 0) & correct
    ax.scatter(coords[m, 0], coords[m, 1], coords[m, 2],
               c=ROSE, s=28, alpha=0.9, label="Malignant · correct", depthshade=True)
    m = (y_np == 1) & correct
    ax.scatter(coords[m, 0], coords[m, 1], coords[m, 2],
               c=TEAL, s=28, alpha=0.9, label="Benign · correct", depthshade=True)
    m = ~correct
    if m.any():
        ax.scatter(
            coords[m, 0], coords[m, 1], coords[m, 2],
            c=AMBER, s=90, marker="D", edgecolors="white", linewidths=0.6,
            label="Misclassified", depthshade=True,
        )

    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({var[2]:.1f}%)")
    ax.view_init(elev=18, azim=40)
    leg = ax.legend(loc="upper left", fontsize=9, frameon=True)
    leg.get_frame().set_facecolor(PANEL)
    leg.get_frame().set_edgecolor(GRID)
    for t in leg.get_texts():
        t.set_color(TEXT)

    fig.suptitle(
        "3D Classification Space · Logistic Regression (Breast Cancer)",
        color=TEXT, fontsize=14, y=0.98,
    )
    fig.tight_layout()
    return save_fig(fig, "03_classification_pca_3d.png")


# ---------------------------------------------------------------------------
# 4. Probability surface 3D
# ---------------------------------------------------------------------------

def fig_probability_surface() -> Path:
    cancer = load_breast_cancer(as_frame=True)
    X, y = cancer.data, cancer.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    model = joblib.load(MODELS / "clf_logistic_regression.joblib")

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    tr2 = pca.fit_transform(Xtr_s)
    te2 = pca.transform(Xte_s)
    var = pca.explained_variance_ratio_ * 100

    surf_model = LR(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    surf_model.fit(tr2, y_train)
    true_prob = model.predict_proba(X_test)[:, 1]

    pad = 0.8
    gx = np.linspace(te2[:, 0].min() - pad, te2[:, 0].max() + pad, 50)
    gy = np.linspace(te2[:, 1].min() - pad, te2[:, 1].max() + pad, 50)
    GX, GY = np.meshgrid(gx, gy)
    GZ = surf_model.predict_proba(np.c_[GX.ravel(), GY.ravel()])[:, 1].reshape(GX.shape)

    fig = plt.figure(figsize=(10.5, 7.8), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_ax3d(ax, "P(benign) surface · gold plane = 0.5 threshold")

    surf = ax.plot_surface(
        GX, GY, GZ, cmap="coolwarm", alpha=0.78, linewidth=0, antialiased=True, shade=True,
    )
    ax.plot_surface(
        GX, GY, np.full_like(GZ, 0.5), color=AMBER, alpha=0.18, linewidth=0,
    )

    y_np = y_test.to_numpy()
    m0 = y_np == 0
    m1 = y_np == 1
    ax.scatter(te2[m0, 0], te2[m0, 1], true_prob[m0], c=ROSE, s=28, label="Malignant (true)", depthshade=True)
    ax.scatter(te2[m1, 0], te2[m1, 1], true_prob[m1], c=SKY, s=28, label="Benign (true)", depthshade=True)

    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_zlabel("P(benign)")
    ax.set_zlim(0, 1)
    ax.view_init(elev=24, azim=-50)
    cb = fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08)
    cb.set_label("P(benign)", color=MUTED, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=MUTED)
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=MUTED)
    leg = ax.legend(loc="upper left", fontsize=9)
    leg.get_frame().set_facecolor(PANEL)
    leg.get_frame().set_edgecolor(GRID)
    for t in leg.get_texts():
        t.set_color(TEXT)

    fig.suptitle(
        "3D Probability Surface · Decision Landscape",
        color=TEXT, fontsize=14, y=0.98,
    )
    fig.tight_layout()
    return save_fig(fig, "04_classification_probability_surface_3d.png")


# ---------------------------------------------------------------------------
# 5. Model comparison 3D bars
# ---------------------------------------------------------------------------

def fig_model_comparison() -> Path:
    reg = json.loads((ROOT / "outputs" / "regression_summary.json").read_text())
    clf = json.loads((ROOT / "outputs" / "classification_summary.json").read_text())

    fig = plt.figure(figsize=(14, 6.5), facecolor=BG)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    style_ax3d(ax1, "Regression · higher = better")
    style_ax3d(ax2, "Classification · higher = better")

    # Regression scores
    reg_models = list(reg["metrics"].keys())
    reg_colors = ["#64748B", "#F59E0B", TEAL]
    for i, mname in enumerate(reg_models):
        mets = reg["metrics"][mname]
        vals = [1 / (1 + mets["MAE"]), 1 / (1 + mets["RMSE"]), mets["R2"]]
        xs = np.array([0, 1, 2])
        ys = np.full(3, i)
        ax1.plot(xs, ys, vals, color=reg_colors[i], linewidth=2.5, marker="o", markersize=7, label=mname)
        for x, z in zip(xs, vals):
            ax1.plot([x, x], [i, i], [0, z], color=reg_colors[i], linewidth=1.2, alpha=0.7)

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["1/(1+MAE)", "1/(1+RMSE)", "R²"], fontsize=8, color=MUTED)
    ax1.set_yticks(range(len(reg_models)))
    ax1.set_yticklabels(reg_models, fontsize=8, color=MUTED)
    ax1.set_zlim(0, 1)
    ax1.set_zlabel("Score")
    ax1.view_init(elev=20, azim=35)
    leg1 = ax1.legend(fontsize=8, loc="upper left")
    leg1.get_frame().set_facecolor(PANEL)
    for t in leg1.get_texts():
        t.set_color(TEXT)

    # Classification scores
    clf_models = list(clf["metrics"].keys())
    clf_metric_names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    clf_colors = [TEAL, "#64748B", "#F59E0B"]
    for i, mname in enumerate(clf_models):
        mets = clf["metrics"][mname]
        vals = [mets[k] for k in clf_metric_names]
        xs = np.arange(len(clf_metric_names))
        ys = np.full(len(xs), i)
        ax2.plot(xs, ys, vals, color=clf_colors[i], linewidth=2.5, marker="o", markersize=6, label=mname)
        for x, z in zip(xs, vals):
            ax2.plot([x, x], [i, i], [0.90, z], color=clf_colors[i], linewidth=1.2, alpha=0.7)

    ax2.set_xticks(range(len(clf_metric_names)))
    ax2.set_xticklabels(clf_metric_names, fontsize=7, color=MUTED, rotation=15)
    ax2.set_yticks(range(len(clf_models)))
    ax2.set_yticklabels(clf_models, fontsize=8, color=MUTED)
    ax2.set_zlim(0.90, 1.0)
    ax2.set_zlabel("Score")
    ax2.view_init(elev=20, azim=35)
    leg2 = ax2.legend(fontsize=8, loc="upper left")
    leg2.get_frame().set_facecolor(PANEL)
    for t in leg2.get_texts():
        t.set_color(TEXT)

    fig.suptitle("3D Model Comparison Profiles", color=TEXT, fontsize=14, y=0.98)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.06, wspace=0.12)
    return save_fig(fig, "05_model_comparison_3d.png")


# ---------------------------------------------------------------------------
# 6. Feature importance 3D rings
# ---------------------------------------------------------------------------

def fig_feature_importance() -> Path:
    housing = fetch_california_housing(as_frame=True)
    cancer = load_breast_cancer(as_frame=True)
    rf_reg = joblib.load(MODELS / "reg_random_forest.joblib")
    rf_clf = joblib.load(MODELS / "clf_random_forest.joblib")

    reg_imp = pd.Series(rf_reg.feature_importances_, index=housing.feature_names).sort_values(ascending=False)
    clf_imp = (
        pd.Series(rf_clf.feature_importances_, index=cancer.feature_names)
        .sort_values(ascending=False)
        .head(12)
    )

    def draw_ring(ax, importances: pd.Series, title: str):
        style_ax3d(ax, title)
        n = len(importances)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii = importances.values
        x = np.cos(angles)
        y = np.sin(angles)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(th), np.sin(th), np.zeros_like(th), color=GRID, linewidth=1.2)
        colors = cm.viridis(radii / radii.max())
        for i in range(n):
            ax.plot([x[i], x[i]], [y[i], y[i]], [0, radii[i]], color=colors[i], linewidth=2.2)
            ax.scatter([x[i]], [y[i]], [radii[i]], c=[colors[i]], s=55, edgecolors="white", linewidths=0.4)
            # short labels
            lab = importances.index[i]
            if len(lab) > 16:
                lab = lab[:14] + "…"
            ax.text(x[i] * 1.12, y[i] * 1.12, radii[i] * 1.05, lab, color=MUTED, fontsize=7, ha="center")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("Importance")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.view_init(elev=28, azim=35)

    fig = plt.figure(figsize=(14, 6.5), facecolor=BG)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    draw_ring(ax1, reg_imp, "Housing · RF Feature Importance")
    draw_ring(ax2, clf_imp, "Cancer · RF Feature Importance (Top 12)")
    fig.suptitle("3D Feature Importance Rings · Random Forest", color=TEXT, fontsize=14, y=0.98)
    fig.tight_layout()
    return save_fig(fig, "06_feature_importance_3d.png")


# ---------------------------------------------------------------------------
# Presentation builder (self-contained, embeds PNGs as base64)
# ---------------------------------------------------------------------------

VIZ_META = [
    (
        "01_regression_pca_3d.png",
        "01 · Regression Feature Space (PCA 3D)",
        "Test samples in 3 principal components. Left: colored by actual house value. "
        "Right: colored by absolute prediction error — hot zones show where the model struggles.",
    ),
    (
        "02_regression_residual_3d.png",
        "02 · Residual Landscape (Actual × Pred × Error)",
        "3D residual cloud over the ideal zero-error plane (teal). Gold line marks perfect predictions. "
        "Vertical spread indicates larger errors at higher values.",
    ),
    (
        "03_classification_pca_3d.png",
        "03 · Classification Decision Space (PCA 3D)",
        "Malignant (rose) vs benign (teal) clusters. Amber diamonds mark misclassifications — "
        "the clearest visual of model failure modes.",
    ),
    (
        "04_classification_probability_surface_3d.png",
        "04 · Probability Surface (Decision Landscape)",
        "Predicted P(benign) as a 3D surface. Gold translucent plane = 0.5 decision threshold. "
        "Points show true labels at their model confidence height.",
    ),
    (
        "05_model_comparison_3d.png",
        "05 · 3D Model Comparison Profiles",
        "Side-by-side metric profiles. Higher elevation = better score. Regression errors are mapped "
        "via 1/(1+error) so all axes read as “higher is better.”",
    ),
    (
        "06_feature_importance_3d.png",
        "06 · Feature Importance Rings",
        "Random Forest importances on a radial base; height = contribution. Housing: income & location. "
        "Cancer: concave-points / area features dominate.",
    ),
]


def b64_img(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def build_presentation(image_paths: dict[str, Path]) -> Path:
    # Classic 2D assets (optional embeds)
    classic = {
        "roc": ROOT / "outputs" / "clf_roc_curves.png",
        "cm_lr": ROOT / "outputs" / "clf_logistic_regression_confusion.png",
        "reg_scatter": ROOT / "outputs" / "reg_random_forest_actual_vs_pred.png",
        "reg_resid": ROOT / "outputs" / "reg_random_forest_residuals.png",
    }

    cards_html = []
    for fname, title, desc in VIZ_META:
        src = b64_img(image_paths[fname])
        standalone = OUT3D / fname.replace(".png", ".html")
        interactive = OUT3D / fname.replace(".png", "_interactive.html")
        links = []
        if standalone.exists():
            links.append(
                f'<a class="btn ghost" href="3d/{standalone.name}" target="_blank" rel="noopener">Open full page</a>'
            )
        if interactive.exists():
            links.append(
                f'<a class="btn ghost" href="3d/{interactive.name}" target="_blank" rel="noopener">Interactive (desktop)</a>'
            )
        links_html = "\n                  ".join(links)
        cards_html.append(
            f"""
            <article class="viz-card">
              <div class="viz-img-wrap">
                <img src="{src}" alt="{title}" loading="eager" />
              </div>
              <div class="viz-meta">
                <h3>{title}</h3>
                <p>{desc}</p>
                <div class="viz-actions">
                  <a class="btn" href="3d/images/{fname}" target="_blank" rel="noopener">Open PNG</a>
                  {links_html}
                </div>
              </div>
            </article>
            """
        )

    classic_block = ""
    if all(p.exists() for p in classic.values()):
        classic_block = f"""
        <section id="classic">
          <div class="section-head">
            <div>
              <h2>Classic 2D Evaluation Charts</h2>
              <p>Confusion matrix, ROC, actual-vs-predicted, and residuals for the selected models.</p>
            </div>
            <div class="section-tag">2D Diagnostics</div>
          </div>
          <div class="grid-2">
            <div class="viz-card">
              <div class="viz-img-wrap light">
                <img src="{b64_img(classic['reg_scatter'])}" alt="Actual vs Predicted" />
              </div>
              <div class="viz-meta"><h3>Random Forest · Actual vs Predicted</h3>
              <p>Points near the red diagonal are accurate valuations.</p></div>
            </div>
            <div class="viz-card">
              <div class="viz-img-wrap light">
                <img src="{b64_img(classic['reg_resid'])}" alt="Residuals" />
              </div>
              <div class="viz-meta"><h3>Random Forest · Residual Analysis</h3>
              <p>Residual scatter + histogram for bias / variance checks.</p></div>
            </div>
            <div class="viz-card">
              <div class="viz-img-wrap light">
                <img src="{b64_img(classic['cm_lr'])}" alt="Confusion Matrix" />
              </div>
              <div class="viz-meta"><h3>Logistic Regression · Confusion Matrix</h3>
              <p>True vs predicted class counts on the held-out test set.</p></div>
            </div>
            <div class="viz-card">
              <div class="viz-img-wrap light">
                <img src="{b64_img(classic['roc'])}" alt="ROC Curves" />
              </div>
              <div class="viz-meta"><h3>ROC Curves · All Classifiers</h3>
              <p>Threshold-free ranking quality; AUC near 1.0 is excellent.</p></div>
            </div>
          </div>
        </section>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Predictive Modeling Using Machine Learning — Professional Briefing</title>
<style>
  :root {{
    --bg: #0b1220;
    --panel: #121a2b;
    --border: rgba(148, 163, 184, 0.16);
    --text: #e8eef7;
    --muted: #94a3b8;
    --primary: #38bdf8;
    --teal: #2dd4bf;
    --amber: #fbbf24;
    --indigo: #818cf8;
    --good: #34d399;
    --shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
    --radius: 18px;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
    background:
      radial-gradient(1200px 600px at 10% -10%, rgba(56, 189, 248, 0.12), transparent 60%),
      radial-gradient(900px 500px at 90% 0%, rgba(45, 212, 191, 0.10), transparent 55%),
      var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  a {{ color: var(--primary); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .topnav {{
    position: sticky; top: 0; z-index: 50;
    backdrop-filter: blur(14px);
    background: rgba(11, 18, 32, 0.9);
    border-bottom: 1px solid var(--border);
  }}
  .topnav-inner {{
    max-width: 1180px; margin: 0 auto;
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 22px; gap: 16px;
  }}
  .brand {{ display: flex; align-items: center; gap: 12px; font-weight: 700; }}
  .brand-badge {{
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, var(--primary), var(--teal));
    display: grid; place-items: center; color: #041018; font-weight: 800; font-size: 14px;
  }}
  .nav-links {{ display: flex; flex-wrap: wrap; gap: 6px 10px; }}
  .nav-links a {{
    color: var(--muted); font-size: 13px; font-weight: 600; text-decoration: none;
    padding: 6px 10px; border-radius: 999px;
  }}
  .nav-links a:hover {{ color: var(--text); background: rgba(148,163,184,0.08); }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 80px; }}
  .hero {{
    display: grid; grid-template-columns: 1.35fr 0.9fr; gap: 24px; margin-bottom: 28px;
  }}
  @media (max-width: 900px) {{
    .hero {{ grid-template-columns: 1fr; }}
    .nav-links {{ display: none; }}
  }}
  .hero-card, .card {{
    background: linear-gradient(180deg, rgba(24,35,56,0.95), rgba(18,26,43,0.98));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
  }}
  .hero-card {{ padding: 34px 32px; }}
  .eyebrow {{
    display: inline-flex; font-size: 12px; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--teal);
    background: rgba(45,212,191,0.08); border: 1px solid rgba(45,212,191,0.22);
    border-radius: 999px; padding: 6px 12px; margin-bottom: 16px;
  }}
  h1 {{ margin: 0 0 12px; font-size: clamp(28px, 4vw, 40px); line-height: 1.15; letter-spacing: -0.02em; }}
  .lead {{ color: var(--muted); font-size: 16px; max-width: 62ch; margin: 0 0 20px; }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .chip {{
    font-size: 12.5px; font-weight: 600; color: var(--text);
    background: rgba(148,163,184,0.08); border: 1px solid var(--border);
    border-radius: 999px; padding: 7px 12px;
  }}
  .chip strong {{ color: var(--primary); }}
  .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 18px; }}
  .kpi {{
    background: rgba(15,23,42,0.55); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px 14px;
  }}
  .kpi .label {{ color: var(--muted); font-size: 11.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }}
  .kpi .value {{ font-size: 24px; font-weight: 800; margin-top: 6px; }}
  .kpi .sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .kpi.good .value {{ color: var(--good); }}
  .kpi.teal .value {{ color: var(--teal); }}
  .kpi.amber .value {{ color: var(--amber); }}
  .kpi.sky .value {{ color: var(--primary); }}
  section {{ margin-top: 34px; }}
  .section-head {{
    display: flex; align-items: end; justify-content: space-between; gap: 16px;
    margin-bottom: 14px; flex-wrap: wrap;
  }}
  .section-head h2 {{ margin: 0; font-size: 22px; }}
  .section-head p {{ margin: 4px 0 0; color: var(--muted); font-size: 14px; }}
  .section-tag {{
    font-size: 11px; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--indigo); background: rgba(129,140,248,0.1);
    border: 1px solid rgba(129,140,248,0.25); border-radius: 8px; padding: 6px 10px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  @media (max-width: 900px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
  .card {{ padding: 22px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 16px; }}
  .card p, .card li {{ color: var(--muted); font-size: 14px; }}
  .card ul {{ margin: 8px 0 0; padding-left: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11.5px; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 700; }}
  td.num {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
  .winner td {{ background: rgba(45, 212, 191, 0.08); }}
  .winner td:first-child {{ box-shadow: inset 3px 0 0 var(--teal); }}
  .badge {{
    display: inline-block; font-size: 10.5px; font-weight: 800; letter-spacing: 0.06em;
    text-transform: uppercase; padding: 3px 8px; border-radius: 999px;
    background: rgba(45,212,191,0.15); color: var(--teal); border: 1px solid rgba(45,212,191,0.3);
  }}
  .viz-card {{
    background: linear-gradient(180deg, rgba(24,35,56,0.95), rgba(18,26,43,0.98));
    border: 1px solid var(--border); border-radius: var(--radius);
    box-shadow: var(--shadow); overflow: hidden; display: flex; flex-direction: column;
  }}
  .viz-img-wrap {{
    width: 100%; background: #0f172a; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center; min-height: 280px;
  }}
  .viz-img-wrap.light {{ background: #f8fafc; }}
  .viz-img-wrap img {{
    width: 100%; height: auto; display: block; max-height: 520px; object-fit: contain;
  }}
  .viz-meta {{ padding: 16px 18px 18px; }}
  .viz-meta h3 {{ margin: 0 0 6px; font-size: 15px; }}
  .viz-meta p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .viz-actions {{ margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 12.5px; font-weight: 700; color: #041018;
    background: linear-gradient(135deg, var(--primary), var(--teal));
    border: none; border-radius: 10px; padding: 9px 14px; text-decoration: none;
  }}
  .btn:hover {{ filter: brightness(1.06); text-decoration: none; }}
  .btn.ghost {{
    color: var(--text); background: transparent; border: 1px solid var(--border);
  }}
  .pipeline {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }}
  @media (max-width: 900px) {{ .pipeline {{ grid-template-columns: 1fr 1fr; }} }}
  .step {{
    background: rgba(15,23,42,0.55); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px;
  }}
  .step .n {{
    width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
    font-size: 12px; font-weight: 800; background: rgba(56,189,248,0.15); color: var(--primary); margin-bottom: 10px;
  }}
  .step h4 {{ margin: 0 0 4px; font-size: 13.5px; }}
  .step p {{ margin: 0; color: var(--muted); font-size: 12.5px; }}
  .callout {{
    border-left: 3px solid var(--primary); background: rgba(56,189,248,0.06);
    border-radius: 0 12px 12px 0; padding: 14px 16px; margin-top: 14px;
    color: var(--muted); font-size: 13.5px;
  }}
  .callout strong {{ color: var(--text); }}
  .notice {{
    margin: 0 0 22px; padding: 14px 16px; border-radius: 14px;
    background: rgba(251, 191, 36, 0.08); border: 1px solid rgba(251, 191, 36, 0.28);
    color: #fde68a; font-size: 13.5px;
  }}
  footer {{
    margin-top: 48px; padding-top: 22px; border-top: 1px solid var(--border);
    color: var(--muted); font-size: 12.5px;
    display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }}
  pre {{
    margin: 10px 0 0; padding: 16px; background: #0b1220; border-radius: 12px;
    border: 1px solid var(--border); color: #cbd5e1; overflow: auto; font-size: 13px; line-height: 1.6;
  }}
</style>
</head>
<body>
  <nav class="topnav">
    <div class="topnav-inner">
      <div class="brand">
        <div class="brand-badge">ML</div>
        <div>Predictive Modeling · Supervised Learning</div>
      </div>
      <div class="nav-links">
        <a href="#overview">Overview</a>
        <a href="#pipeline">Pipeline</a>
        <a href="#regression">Regression</a>
        <a href="#classification">Classification</a>
        <a href="#models-3d">3D Models</a>
        <a href="#classic">2D Charts</a>
        <a href="#outcomes">Outcomes</a>
      </div>
    </div>
  </nav>

  <div class="wrap">
    <div class="notice">
      <strong style="color:#fbbf24;">Offline-safe presentation.</strong>
      All 3D model figures are embedded as high-resolution PNG images (no iframes, no internet required).
      For rotatable Plotly scenes, open the linked HTML files in a desktop browser from the project folder.
    </div>

    <div class="hero" id="overview">
      <div class="hero-card">
        <div class="eyebrow">Professional Technical Briefing</div>
        <h1>Predictive Modeling Using Machine Learning</h1>
        <p class="lead">
          End-to-end supervised learning covering algorithm selection, train/test evaluation,
          and clear <strong style="color:var(--text)">3D model diagnostics</strong> for continuous and categorical outcomes.
        </p>
        <div class="meta-row">
          <div class="chip"><strong>Scope:</strong> Regression + Classification</div>
          <div class="chip"><strong>Algorithms:</strong> Linear / Logistic · Trees · Random Forest</div>
          <div class="chip"><strong>Stack:</strong> scikit-learn · Matplotlib 3D · Python</div>
        </div>
      </div>
      <div class="card" style="padding:0; overflow:hidden;">
        <div class="kpi-grid">
          <div class="kpi teal">
            <div class="label">Best Regression R²</div>
            <div class="value">0.799</div>
            <div class="sub">Random Forest · Housing</div>
          </div>
          <div class="kpi good">
            <div class="label">Best Classification AUC</div>
            <div class="value">0.998</div>
            <div class="sub">Logistic Regression · Cancer</div>
          </div>
          <div class="kpi sky">
            <div class="label">Models Trained</div>
            <div class="value">6</div>
            <div class="sub">3 per learning task</div>
          </div>
          <div class="kpi amber">
            <div class="label">3D Visual Assets</div>
            <div class="value">6</div>
            <div class="sub">Static + interactive</div>
          </div>
        </div>
      </div>
    </div>

    <section id="pipeline">
      <div class="section-head">
        <div>
          <h2>Supervised Learning Pipeline</h2>
          <p>Production-grade workflow applied consistently to both tasks.</p>
        </div>
        <div class="section-tag">Methodology</div>
      </div>
      <div class="pipeline">
        <div class="step"><div class="n">1</div><h4>Data Acquisition</h4><p>Curated sklearn datasets with ground-truth targets.</p></div>
        <div class="step"><div class="n">2</div><h4>Train / Test Split</h4><p>80/20 regression · 75/25 stratified classification.</p></div>
        <div class="step"><div class="n">3</div><h4>Model Training</h4><p>Linear baselines + Decision Tree + Random Forest.</p></div>
        <div class="step"><div class="n">4</div><h4>Evaluation</h4><p>Task metrics + residual / ROC / 3D diagnostics.</p></div>
        <div class="step"><div class="n">5</div><h4>Inference</h4><p>Persisted .joblib models + CLI predictor.</p></div>
      </div>
      <div class="callout">
        <strong>Design principle:</strong> Compare a scaled linear baseline against tree ensembles.
        Complexity is justified only when held-out metrics improve.
      </div>
    </section>

    <section id="regression">
      <div class="section-head">
        <div>
          <h2>Regression · California Housing</h2>
          <p>Predict median house value ($100k units) from 8 features · n = 20,640.</p>
        </div>
        <div class="section-tag">Continuous Target</div>
      </div>
      <div class="card" style="padding:0; overflow:hidden;">
        <table>
          <thead>
            <tr><th>Model</th><th>MAE ↓</th><th>MSE ↓</th><th>RMSE ↓</th><th>R² ↑</th><th>Status</th></tr>
          </thead>
          <tbody>
            <tr><td>Linear Regression</td><td class="num">0.5332</td><td class="num">0.5559</td><td class="num">0.7456</td><td class="num">0.5758</td><td>Baseline</td></tr>
            <tr><td>Decision Tree</td><td class="num">0.4177</td><td class="num">0.3752</td><td class="num">0.6126</td><td class="num">0.7137</td><td>Improved</td></tr>
            <tr class="winner"><td>Random Forest</td><td class="num">0.3327</td><td class="num">0.2637</td><td class="num">0.5135</td><td class="num">0.7987</td><td><span class="badge">Selected</span></td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section id="classification">
      <div class="section-head">
        <div>
          <h2>Classification · Breast Cancer Wisconsin</h2>
          <p>Predict malignant vs benign from 30 cell-nucleus features · n = 569.</p>
        </div>
        <div class="section-tag">Binary Target</div>
      </div>
      <div class="card" style="padding:0; overflow:hidden;">
        <table>
          <thead>
            <tr><th>Model</th><th>Accuracy ↑</th><th>Precision ↑</th><th>Recall ↑</th><th>F1 ↑</th><th>ROC-AUC ↑</th><th>Status</th></tr>
          </thead>
          <tbody>
            <tr class="winner"><td>Logistic Regression</td><td class="num">0.9650</td><td class="num">0.9885</td><td class="num">0.9556</td><td class="num">0.9718</td><td class="num">0.9977</td><td><span class="badge">Selected</span></td></tr>
            <tr><td>Decision Tree</td><td class="num">0.9231</td><td class="num">0.9647</td><td class="num">0.9111</td><td class="num">0.9371</td><td class="num">0.9426</td><td>Weakest</td></tr>
            <tr><td>Random Forest</td><td class="num">0.9580</td><td class="num">0.9667</td><td class="num">0.9667</td><td class="num">0.9667</td><td class="num">0.9952</td><td>Strong</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section id="models-3d">
      <div class="section-head">
        <div>
          <h2>3D Model Visualizations</h2>
          <p>High-resolution 3D diagnostics embedded below — guaranteed to display offline.</p>
        </div>
        <div class="section-tag">3D Evaluation Lab</div>
      </div>
      <div class="grid-2">
        {''.join(cards_html)}
      </div>
    </section>

    {classic_block}

    <section id="outcomes">
      <div class="section-head">
        <div>
          <h2>Expected Outcomes · Skills Demonstrated</h2>
          <p>Mapped to supervised learning and model evaluation competencies.</p>
        </div>
        <div class="section-tag">Learning Goals</div>
      </div>
      <div class="grid-3">
        <div class="card">
          <h3>Supervised Learning</h3>
          <ul>
            <li>Regression vs classification framing</li>
            <li>Train/test discipline & stratification</li>
            <li>Linear models, trees, ensembles</li>
          </ul>
        </div>
        <div class="card">
          <h3>Model Evaluation</h3>
          <ul>
            <li>MAE, RMSE, R² for continuous targets</li>
            <li>Precision, Recall, F1, ROC-AUC</li>
            <li>Confusion matrices & residual diagnostics</li>
          </ul>
        </div>
        <div class="card">
          <h3>Communication</h3>
          <ul>
            <li>3D visual storytelling</li>
            <li>Metric scorecards for stakeholders</li>
            <li>Reproducible pipeline + inference CLI</li>
          </ul>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>How to Reproduce</h3>
        <pre>cd predictive-modeling
pip install -r requirements.txt
cd src
python run_all.py                 # train models + classic plots
python generate_3d_static.py      # rebuild 3D PNGs + this presentation
python generate_3d_visuals.py     # optional interactive Plotly HTML</pre>
      </div>
    </section>

    <footer>
      <div>Predictive Modeling Using Machine Learning · Supervised Learning Portfolio</div>
      <div>All images embedded · works offline in sandboxed viewers</div>
    </footer>
  </div>
</body>
</html>
"""
    out = ROOT / "outputs" / "Professional_Presentation.html"
    out.write_text(html, encoding="utf-8")
    print(f"Presentation written: {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def main() -> None:
    print("Generating static 3D model figures...")
    paths = [
        fig_regression_pca(),
        fig_residual_landscape(),
        fig_classification_pca(),
        fig_probability_surface(),
        fig_model_comparison(),
        fig_feature_importance(),
    ]
    image_map = {p.name: p for p in paths}
    build_presentation(image_map)
    print("\nDone. Open: outputs/Professional_Presentation.html")


if __name__ == "__main__":
    main()
