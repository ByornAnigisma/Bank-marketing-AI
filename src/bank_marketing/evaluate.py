"""Metrics, threshold choice and plots."""

import matplotlib

# use a backend that works without a screen (needed for CI and Docker)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.bank_marketing import config


def compute_metrics(y_true, proba, threshold=0.5):
    """Return a dictionary of simple metrics for one set of predictions."""
    # turn probabilities into yes/no using the threshold
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def choose_threshold(y_true, proba):
    """Pick the threshold with the lowest business cost."""
    best_threshold = 0.5
    best_cost = None

    # try thresholds from 0.05 to 0.95
    for threshold in np.arange(0.05, 0.96, 0.01):
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        cost = fp * config.COST_FALSE_POSITIVE + fn * config.COST_FALSE_NEGATIVE
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
    return round(best_threshold, 2)


def save_plots(y_true, proba, threshold, path):
    """Save ROC, precision-recall, calibration and confusion matrix in one image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, proba)
    axes[0, 0].plot(fpr, tpr)
    axes[0, 0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0, 0].set_title("ROC curve")
    axes[0, 0].set_xlabel("False positive rate")
    axes[0, 0].set_ylabel("True positive rate")

    # precision-recall curve
    precision, recall, _ = precision_recall_curve(y_true, proba)
    axes[0, 1].plot(recall, precision)
    axes[0, 1].set_title("Precision-recall curve")
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")

    # calibration curve (are probabilities honest?)
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    axes[1, 0].plot(mean_pred, frac_pos, marker="o")
    axes[1, 0].plot([0, 1], [0, 1], "--", color="grey")
    axes[1, 0].set_title("Calibration curve")
    axes[1, 0].set_xlabel("Predicted probability")
    axes[1, 0].set_ylabel("Actual share of yes")

    # confusion matrix at the chosen threshold
    pred = (proba >= threshold).astype(int)
    matrix = confusion_matrix(y_true, pred, labels=[0, 1])
    axes[1, 1].imshow(matrix, cmap="Blues")
    for row in range(2):
        for col in range(2):
            axes[1, 1].text(col, row, matrix[row, col], ha="center", va="center")
    axes[1, 1].set_xticks([0, 1], ["No", "Yes"])
    axes[1, 1].set_yticks([0, 1], ["No", "Yes"])
    axes[1, 1].set_title(f"Confusion matrix (threshold {threshold})")
    axes[1, 1].set_xlabel("Predicted")
    axes[1, 1].set_ylabel("Actual")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
