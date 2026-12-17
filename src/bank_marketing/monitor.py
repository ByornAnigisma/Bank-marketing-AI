"""Simple monitoring: log predictions and detect data drift with PSI."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.bank_marketing import config

# common rule of thumb: PSI < 0.1 fine, 0.1-0.25 watch, > 0.25 drift
PSI_WATCH = 0.1
PSI_ALERT = 0.25


def build_reference_stats(X_train):
    """Save the training data shape so new data can be compared later."""
    stats = {"numeric": {}, "categorical": {}}

    # numeric columns: store decile edges and the share of rows in each bin
    for col in config.NUMERIC_COLUMNS:
        edges = np.unique(np.quantile(X_train[col], np.linspace(0, 1, 11)))
        shares = _bin_shares(X_train[col], edges)
        stats["numeric"][col] = {"edges": edges.tolist(), "shares": shares.tolist()}

    # categorical columns: store the share of each category
    for col in config.CATEGORICAL_COLUMNS:
        shares = X_train[col].value_counts(normalize=True)
        stats["categorical"][col] = {k: float(v) for k, v in shares.items()}
    return stats


def _bin_shares(values, edges):
    """Share of values in each bin (outer bins are open-ended)."""
    inner_edges = edges[1:-1]
    bin_ids = np.digitize(values, inner_edges)
    counts = np.bincount(bin_ids, minlength=len(edges) - 1)
    return counts / max(counts.sum(), 1)


def psi_from_shares(expected, actual):
    """Population Stability Index between two lists of shares."""
    # small number avoids log(0) and division by zero
    expected = np.clip(np.array(expected, dtype=float), 1e-4, None)
    actual = np.clip(np.array(actual, dtype=float), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def compute_drift(new_data, reference):
    """Return a PSI value for each input column."""
    result = {}

    for col, info in reference["numeric"].items():
        edges = np.array(info["edges"])
        actual = _bin_shares(new_data[col], edges)
        result[col] = round(psi_from_shares(info["shares"], actual), 4)

    for col, expected_shares in reference["categorical"].items():
        categories = list(expected_shares.keys())
        actual_counts = new_data[col].value_counts(normalize=True)
        expected = [expected_shares[c] for c in categories]
        actual = [float(actual_counts.get(c, 0.0)) for c in categories]
        # share of values never seen in training goes into an extra "other" bucket
        expected.append(0.0)
        actual.append(max(0.0, 1.0 - sum(actual)))
        result[col] = round(psi_from_shares(expected, actual), 4)
    return result


def drift_status(psi_value):
    """Turn a PSI number into a simple label."""
    if psi_value >= PSI_ALERT:
        return "ALERT"
    if psi_value >= PSI_WATCH:
        return "WATCH"
    return "OK"


def log_prediction(record, probability, decision, model_version):
    """Append one prediction to a JSON-lines log file."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    line = {
        "time": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "probability": round(float(probability), 4),
        "decision": decision,
        "inputs": record,
    }
    with open(config.PREDICTION_LOG, "a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def load_logged_inputs(path=None):
    """Read logged prediction inputs back into a DataFrame."""
    path = path or config.PREDICTION_LOG
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    with open(path, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    inputs = pd.DataFrame([row["inputs"] for row in rows])
    outputs = pd.DataFrame(
        [{"probability": r["probability"], "decision": r["decision"]} for r in rows]
    )
    return inputs, outputs


def run_drift_report(min_rows=200):
    """Compare logged inputs with training data and print a small report."""
    reference = json.loads(config.REFERENCE_FILE.read_text())
    inputs, outputs = load_logged_inputs()

    if len(inputs) < min_rows:
        print(f"Only {len(inputs)} logged predictions. Need at least {min_rows}.")
        return None

    drift = compute_drift(inputs, reference)
    print(f"Predictions logged: {len(inputs)}")
    print(f"Average predicted probability: {outputs['probability'].mean():.3f}")
    print(f"Share predicted 'yes': {(outputs['decision'] == 'contact').mean():.3f}")
    print("\nFeature drift (PSI):")
    for col, value in sorted(drift.items(), key=lambda item: -item[1]):
        print(f"  {col:<16} {value:<8} {drift_status(value)}")
    return drift


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Drift report from logged predictions")
    parser.add_argument("--min-rows", type=int, default=200, help="fewer rows give noisy PSI")
    run_drift_report(min_rows=parser.parse_args().min_rows)
