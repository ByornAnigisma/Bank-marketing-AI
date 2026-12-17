"""Download and load the Bank Marketing dataset."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.bank_marketing import config


def download_data(force=False):
    """Download the UCI zip file and extract bank-additional-full.csv."""
    # skip the download if the file is already there
    if config.DATA_FILE.exists() and not force:
        print(f"Data already exists: {config.DATA_FILE}")
        return config.DATA_FILE

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {config.DATA_URL} ...")
    with urllib.request.urlopen(config.DATA_URL, timeout=60) as response:
        outer_zip = zipfile.ZipFile(io.BytesIO(response.read()))

    # the UCI zip contains another zip called bank-additional.zip
    inner_bytes = outer_zip.read("bank-additional.zip")
    inner_zip = zipfile.ZipFile(io.BytesIO(inner_bytes))

    # copy the full csv file into data/raw
    csv_bytes = inner_zip.read("bank-additional/bank-additional-full.csv")
    config.DATA_FILE.write_bytes(csv_bytes)
    print(f"Saved: {config.DATA_FILE}")
    return config.DATA_FILE


def clean_column_names(df):
    """Make column names simple: 'emp.var.rate' becomes 'emp_var_rate'."""
    df = df.copy()
    df.columns = [name.strip().replace(".", "_") for name in df.columns]
    return df


def load_data(path=None):
    """Read the csv file and return a clean DataFrame with y as 0/1."""
    path = Path(path) if path else config.DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m src.bank_marketing.data"
        )

    # this file uses ';' as the separator
    df = pd.read_csv(path, sep=";")
    df = clean_column_names(df)

    # turn the yes/no target into 1/0
    df[config.TARGET] = (df[config.TARGET] == "yes").astype(int)
    return df


def split_features_target(df):
    """Return X (input columns only) and y (target)."""
    # duration is dropped on purpose because it is only known after the call
    X = df[config.INPUT_COLUMNS].copy()
    y = df[config.TARGET].copy()
    return X, y


if __name__ == "__main__":
    # running this file directly downloads the data
    download_data()
