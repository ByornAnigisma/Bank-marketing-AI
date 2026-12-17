"""Extra analysis saved as JSON so the dashboard can show it without the raw data."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score

from src.bank_marketing import config


def build_eda_summary(df):
    """Simple facts about the full dataset (class balance, yes rate by column, leakage)."""
    target = config.TARGET
    summary = {
        "rows": int(len(df)),
        "yes_rate": round(float(df[target].mean()), 4),
        "class_counts": {"no": int((df[target] == 0).sum()), "yes": int((df[target] == 1).sum())},
    }

    # yes rate for every value of every categorical column
    summary["yes_rate_by_category"] = {
        col: df.groupby(col)[target].mean().round(4).to_dict() for col in config.CATEGORICAL_COLUMNS
    }
    summary["rows_by_category"] = {
        col: df[col].value_counts().to_dict() for col in config.CATEGORICAL_COLUMNS
    }

    # average of each numeric column for no and yes customers
    means = df.groupby(target)[config.NUMERIC_COLUMNS].mean().round(3)
    summary["numeric_means"] = {"no": means.loc[0].to_dict(), "yes": means.loc[1].to_dict()}

    # histogram of euribor3m for no and yes (shared bins)
    bins = np.linspace(df["euribor3m"].min(), df["euribor3m"].max(), 21)
    summary["euribor_hist"] = {"bins": [round(float(b), 2) for b in bins[:-1]]}
    for label, value in [("no", 0), ("yes", 1)]:
        counts, _ = np.histogram(df.loc[df[target] == value, "euribor3m"], bins=bins, density=True)
        summary["euribor_hist"][label] = [round(float(c), 4) for c in counts]

    # why we drop duration: yes rate for short and long calls
    summary["duration_check"] = {
        "avg_seconds_no": round(float(df.loc[df[target] == 0, "duration"].mean()), 1),
        "avg_seconds_yes": round(float(df.loc[df[target] == 1, "duration"].mean()), 1),
        "yes_rate_under_60s": round(float(df.loc[df["duration"] < 60, target].mean()), 4),
        "yes_rate_over_600s": round(float(df.loc[df["duration"] > 600, target].mean()), 4),
    }

    # correlation of numeric columns with the target
    numeric = df[config.NUMERIC_COLUMNS + [target]]
    corr = numeric.corr()[target].drop(target).round(3)
    summary["correlation_with_target"] = corr.to_dict()
    return summary


def build_importance(pipeline, X_test, y_test):
    """Permutation importance: drop in PR-AUC when one column is shuffled."""
    sample = X_test.sample(n=min(3000, len(X_test)), random_state=config.RANDOM_STATE)
    result = permutation_importance(
        pipeline, sample, y_test.loc[sample.index],
        scoring="average_precision", n_repeats=3, random_state=config.RANDOM_STATE,
    )
    importance = pd.Series(result.importances_mean, index=X_test.columns)
    importance = importance.sort_values(ascending=False)
    return {col: round(float(value), 5) for col, value in importance.items()}


def build_cost_curve(y_true, proba):
    """Total business cost for each threshold (used to show why we chose ours)."""
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.05):
        pred = (proba >= threshold).astype(int)
        _, fp, fn, _ = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        cost = fp * config.COST_FALSE_POSITIVE + fn * config.COST_FALSE_NEGATIVE
        rows.append({"threshold": round(float(threshold), 2), "cost": int(cost)})
    return rows


def build_gains(y_true, proba):
    """Share of all buyers found when calling the top 10%, 20%, ... of customers."""
    order = np.argsort(-proba)
    sorted_y = np.array(y_true)[order]
    total_yes = max(sorted_y.sum(), 1)
    rows = []
    for percent in range(10, 101, 10):
        top = int(len(sorted_y) * percent / 100)
        rows.append({"customers_called_pct": percent,
                     "buyers_found_pct": round(float(sorted_y[:top].sum() / total_yes * 100), 1)})
    return rows


def build_age_groups(X_test, y_test, proba, threshold):
    """Responsible AI check: model results for each age group."""
    labels = ["<=30", "31-45", "46-60", "60+"]
    groups = pd.cut(X_test["age"], bins=[0, 30, 45, 60, 120], labels=labels)
    y_array = np.array(y_test)
    rows = []
    for group in groups.cat.categories:
        mask = (groups == group).values
        pred = (proba[mask] >= threshold).astype(int)
        has_both_classes = len(set(y_array[mask])) == 2
        rows.append({
            "age_group": str(group),
            "customers": int(mask.sum()),
            "actual_yes_rate": round(float(y_array[mask].mean()), 3),
            "predicted_contact_rate": round(float(pred.mean()), 3),
            "recall": round(float(recall_score(y_array[mask], pred, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(y_array[mask], proba[mask])), 3)
            if has_both_classes else None,
        })
    return rows
