"""Tests for loading data and building features."""

import pandas as pd

from src.bank_marketing import config
from src.bank_marketing.data import clean_column_names, load_data, split_features_target
from src.bank_marketing.features import add_features, build_preprocessor


def test_column_names_are_cleaned():
    df = pd.DataFrame({"emp.var.rate": [1], "nr.employed": [2]})
    assert list(clean_column_names(df).columns) == ["emp_var_rate", "nr_employed"]


def test_load_data_target_is_zero_one(trained_env):
    df = load_data(trained_env["data_file"])
    assert set(df[config.TARGET].unique()) <= {0, 1}


def test_duration_is_not_used_as_input(trained_env):
    df = load_data(trained_env["data_file"])
    X, _ = split_features_target(df)
    assert config.LEAKY_COLUMN not in X.columns
    assert list(X.columns) == config.INPUT_COLUMNS


def test_add_features_handles_pdays_999(synthetic_df):
    df = clean_column_names(synthetic_df)
    out = add_features(df)
    # never-contacted customers (999) get flag 0 and pdays 0
    never = out[df["pdays"] == 999]
    assert (never["previously_contacted"] == 0).all()
    assert (never["pdays"] == 0).all()


def test_preprocessor_ignores_unknown_category(synthetic_df):
    df = clean_column_names(synthetic_df)
    X = add_features(df[config.INPUT_COLUMNS])
    preprocessor = build_preprocessor().fit(X)
    new_row = X.iloc[[0]].copy()
    new_row["job"] = "astronaut"
    # should not raise an error
    assert preprocessor.transform(new_row).shape[0] == 1
