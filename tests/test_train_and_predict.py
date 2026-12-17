"""Tests for the training pipeline and the predictor."""

import json

import numpy as np

from src.bank_marketing import config
from src.bank_marketing.evaluate import choose_threshold, compute_metrics
from src.bank_marketing.predict import Predictor

SAMPLE = {
    "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "campaign": 2, "pdays": 999,
    "previous": 0, "poutcome": "nonexistent", "emp_var_rate": 1.1,
    "cons_price_idx": 93.994, "cons_conf_idx": -36.4, "euribor3m": 4.857,
    "nr_employed": 5191.0,
}


def test_training_creates_all_files(trained_env):
    assert config.MODEL_FILE.exists()
    assert config.METADATA_FILE.exists()
    assert config.REFERENCE_FILE.exists()
    assert config.METRICS_FILE.exists()
    assert config.ANALYSIS_FILE.exists()


def test_model_beats_baseline(trained_env):
    metrics = json.loads(config.METRICS_FILE.read_text())
    # the baseline cannot rank customers, so its ROC-AUC is 0.5
    assert metrics["final_test"]["roc_auc"] > metrics["baseline_test"]["roc_auc"]


def test_predictor_returns_valid_output(trained_env):
    result = Predictor().predict_one(SAMPLE)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["decision"] in ("contact", "do_not_contact")


def test_predictor_is_deterministic(trained_env):
    predictor = Predictor()
    assert predictor.predict_one(SAMPLE) == predictor.predict_one(SAMPLE)


def test_compute_metrics_perfect_case():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_metrics(y, proba, 0.5)
    assert metrics["roc_auc"] == 1.0 and metrics["recall"] == 1.0


def test_choose_threshold_is_low_when_misses_are_costly():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    # missing a buyer costs more than a wasted call, so threshold should be below 0.5
    assert choose_threshold(y, proba) < 0.5


def test_analysis_file_has_all_sections(trained_env):
    analysis = json.loads(config.ANALYSIS_FILE.read_text())
    for key in ["eda", "importance", "cost_curve", "gains", "age_groups"]:
        assert key in analysis
