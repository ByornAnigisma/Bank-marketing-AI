"""Feature engineering and the preprocessing step shared by training and the API."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.bank_marketing import config


def add_features(df):
    """Create simple extra columns from the raw inputs."""
    df = df.copy()

    # pdays = 999 means the client was never contacted before
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)

    # replace 999 with 0 so the number is not misleading
    df["pdays"] = np.where(df["pdays"] == 999, 0, df["pdays"])
    return df


def build_preprocessor():
    """Scale numbers and one-hot encode categories."""
    numeric_cols = config.NUMERIC_COLUMNS + ["previously_contacted"]

    column_step = ColumnTransformer(
        transformers=[
            ("numbers", StandardScaler(), numeric_cols),
            (
                "categories",
                # unknown categories at prediction time are ignored instead of crashing
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return column_step


def build_feature_steps():
    """Return the two preprocessing steps as (name, step) pairs for a Pipeline."""
    return [
        ("add_features", FunctionTransformer(add_features)),
        ("preprocess", build_preprocessor()),
    ]
