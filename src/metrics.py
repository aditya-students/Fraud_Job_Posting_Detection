"""Comprehensive classification metrics and visualization utilities."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)


def compute_all_metrics(y_true, y_pred, y_score=None, model_name="Model"):
    """Compute all 15 classification metrics with fraudulent (1) as positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    fraud_prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    fraud_rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    fraud_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    if y_score is not None:
        y_score = np.asarray(y_score)
        try:
            roc_auc = float(roc_auc_score(y_true, y_score))
        except ValueError:
            roc_auc = float("nan")
        try:
            pr_auc = float(average_precision_score(y_true, y_score))
        except ValueError:
            pr_auc = float("nan")
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(fraud_prec), 4),
        "recall": round(float(fraud_rec), 4),
        "f1": round(float(fraud_f1), 4),
        "fraud_precision": round(float(fraud_prec), 4),
        "fraud_recall": round(float(fraud_rec), 4),
        "fraud_f1": round(float(fraud_f1), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
        "specificity": round(float(specificity), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": f"[[{tn}, {fp}], [{fn}, {tp}]]",
    }


def save_classification_report_txt(y_true, y_pred, out_path, model_name="Model"):
    """Save text classification report for a model."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true, y_pred, target_names=["Legitimate (0)", "Fraudulent (1)"], digits=4, zero_division=0
    )
    content = f"Classification Report — {model_name}\n{'=' * 60}\n{report}\n"
    Path(out_path).write_text(content, encoding="utf-8")


def plot_confusion_matrix_heatmap(cm, out_path, title="Confusion Matrix"):
    """Save a clean confusion matrix heatmap."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legitimate (0)", "Fraudulent (1)"],
        yticklabels=["Legitimate (0)", "Fraudulent (1)"],
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_curves(y_true, model_scores: dict, out_path, title="ROC Curves — Model Comparison"):
    """Plot ROC curves for multiple models."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, y_score in model_scores.items():
        if y_score is None:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Fraud Recall)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pr_curves(y_true, model_scores: dict, out_path, title="Precision-Recall Curves — Model Comparison"):
    """Plot Precision-Recall curves for multiple models."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    baseline_rate = float(np.mean(y_true))
    for name, y_score in model_scores.items():
        if y_score is None:
            continue
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {ap:.4f})")
    ax.axhline(baseline_rate, color="gray", linestyle="--", alpha=0.7, label=f"No-skill baseline ({baseline_rate:.4f})")
    ax.set_xlabel("Recall (Fraud Class)")
    ax.set_ylabel("Precision (Fraud Class)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_model_comparison_bar(df_results: pd.DataFrame, out_path, title="Model Performance Comparison (Test Set)"):
    """Plot grouped horizontal bar chart comparing Fraud F1, Fraud Recall, Fraud Precision, and PR-AUC."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    metrics_cols = ["fraud_precision", "fraud_recall", "fraud_f1", "pr_auc"]
    plot_df = df_results.set_index("model")[metrics_cols].sort_values("fraud_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.7 * len(plot_df))))
    plot_df.plot(kind="barh", ax=ax, width=0.75, colormap="viridis")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(["Fraud Precision", "Fraud Recall", "Fraud F1", "PR-AUC"], loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
