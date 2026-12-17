"""Shared test setup: train a small model once on fake data inside a temp folder."""

import pytest

from src.bank_marketing import config
from tests.synthetic import make_synthetic_data, save_synthetic_csv


@pytest.fixture(scope="session")
def synthetic_df():
    """Fake data as a DataFrame."""
    return make_synthetic_data(rows=2000, seed=1)


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory):
    """Point all output paths to a temp folder, train once, and share the result."""
    base = tmp_path_factory.mktemp("project")
    data_file = save_synthetic_csv(base / "data" / "bank-additional-full.csv", rows=2500, seed=2)

    # redirect every output file to the temp folder so real files are never touched
    patcher = pytest.MonkeyPatch()
    patcher.setattr(config, "MODELS_DIR", base / "models")
    patcher.setattr(config, "REPORTS_DIR", base / "reports")
    patcher.setattr(config, "LOGS_DIR", base / "logs")
    patcher.setattr(config, "MODEL_FILE", base / "models" / "model.joblib")
    patcher.setattr(config, "METADATA_FILE", base / "models" / "model_metadata.json")
    patcher.setattr(config, "REFERENCE_FILE", base / "models" / "reference_stats.json")
    patcher.setattr(config, "METRICS_FILE", base / "reports" / "metrics.json")
    patcher.setattr(config, "ANALYSIS_FILE", base / "reports" / "analysis.json")
    patcher.setattr(config, "PREDICTION_LOG", base / "logs" / "predictions.jsonl")

    from src.bank_marketing.train import run_training

    metadata = run_training(data_path=data_file, quick=True)
    yield {"base": base, "data_file": data_file, "metadata": metadata}
    patcher.undo()
