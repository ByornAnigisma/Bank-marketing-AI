"""Central settings used by every script (one place to change things)."""

from pathlib import Path

# project root folder (three levels up from this file)
ROOT_DIR = Path(__file__).resolve().parents[2]

# dataset location and download link
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_FILE = RAW_DIR / "bank-additional-full.csv"

# folders for outputs
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"

# files created by the training script and read by the API
MODEL_FILE = MODELS_DIR / "model.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
REFERENCE_FILE = MODELS_DIR / "reference_stats.json"
METRICS_FILE = REPORTS_DIR / "metrics.json"
ANALYSIS_FILE = REPORTS_DIR / "analysis.json"
PREDICTION_LOG = LOGS_DIR / "predictions.jsonl"

# target column and the column we must NOT use (see README: data leakage)
TARGET = "y"
LEAKY_COLUMN = "duration"

# input columns (after renaming dots to underscores)
NUMERIC_COLUMNS = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]
CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

# training settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# business cost idea: a wasted call costs 1, a missed buyer costs 5 (simple assumption)
COST_FALSE_POSITIVE = 1
COST_FALSE_NEGATIVE = 5
