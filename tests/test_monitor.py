"""Tests for drift monitoring."""

import json

from src.bank_marketing import config
from src.bank_marketing.data import clean_column_names
from src.bank_marketing.monitor import (
    build_reference_stats,
    compute_drift,
    drift_status,
    psi_from_shares,
)


def test_psi_is_zero_for_same_shares():
    assert psi_from_shares([0.5, 0.5], [0.5, 0.5]) < 1e-6


def test_psi_grows_when_shares_change():
    assert psi_from_shares([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_drift_status_labels():
    assert drift_status(0.01) == "OK"
    assert drift_status(0.15) == "WATCH"
    assert drift_status(0.40) == "ALERT"


def test_no_drift_on_same_data_and_drift_on_shifted_data(synthetic_df):
    X = clean_column_names(synthetic_df)[config.INPUT_COLUMNS]
    reference = json.loads(json.dumps(build_reference_stats(X)))

    # same data should give almost zero drift
    same = compute_drift(X, reference)
    assert max(same.values()) < 0.05

    # shift age and euribor3m a lot and drift should be flagged
    shifted = X.copy()
    shifted["age"] = shifted["age"] + 30
    shifted["euribor3m"] = shifted["euribor3m"] * 0.3
    drift = compute_drift(shifted, reference)
    assert drift["age"] > 0.25
    assert drift["euribor3m"] > 0.25
