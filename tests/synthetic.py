"""Make a small fake dataset with the same columns as the real one (used by tests and CI)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITAL = ["divorced", "married", "single", "unknown"]
EDUCATION = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
             "professional.course", "university.degree", "unknown"]
YES_NO_UNKNOWN = ["no", "yes", "unknown"]
MONTHS = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS = ["mon", "tue", "wed", "thu", "fri"]


def make_synthetic_data(rows=3000, seed=0):
    """Return a DataFrame that looks like bank-additional-full.csv."""
    rng = np.random.default_rng(seed)

    # previous contact outcome: most customers were never contacted before
    previous = rng.choice([0, 1, 2, 3], size=rows, p=[0.86, 0.10, 0.03, 0.01])
    poutcome = np.where(previous == 0, "nonexistent",
                        rng.choice(["failure", "success"], size=rows, p=[0.7, 0.3]))
    pdays = np.where(previous == 0, 999, rng.integers(1, 30, size=rows))

    df = pd.DataFrame({
        "age": rng.integers(18, 90, size=rows),
        "job": rng.choice(JOBS, size=rows),
        "marital": rng.choice(MARITAL, size=rows),
        "education": rng.choice(EDUCATION, size=rows),
        "default": rng.choice(YES_NO_UNKNOWN, size=rows, p=[0.79, 0.0, 0.21]),
        "housing": rng.choice(YES_NO_UNKNOWN, size=rows),
        "loan": rng.choice(YES_NO_UNKNOWN, size=rows),
        "contact": rng.choice(["cellular", "telephone"], size=rows, p=[0.64, 0.36]),
        "month": rng.choice(MONTHS, size=rows),
        "day_of_week": rng.choice(DAYS, size=rows),
        "duration": rng.integers(0, 1500, size=rows),
        "campaign": rng.integers(1, 15, size=rows),
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "emp.var.rate": rng.choice([-3.4, -1.8, -0.1, 1.1, 1.4], size=rows),
        "cons.price.idx": rng.normal(93.5, 0.6, size=rows).round(3),
        "cons.conf.idx": rng.normal(-40, 5, size=rows).round(1),
        "euribor3m": rng.uniform(0.6, 5.0, size=rows).round(3),
        "nr.employed": rng.choice([4963.6, 5099.1, 5191.0, 5228.1], size=rows),
    })

    # build a yes/no answer that depends on a few columns so models can learn something
    score = (
        -2.2
        - 0.5 * (df["euribor3m"] - 3)
        + 1.5 * (df["poutcome"] == "success")
        + 0.5 * (df["contact"] == "cellular")
        + 0.4 * df["job"].isin(["student", "retired"])
        - 0.08 * df["campaign"]
    )
    probability = 1 / (1 + np.exp(-score))
    df["y"] = np.where(rng.random(rows) < probability, "yes", "no")
    return df


def save_synthetic_csv(path, rows=3000, seed=0):
    """Write the fake data using ';' like the real file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_data(rows, seed).to_csv(path, sep=";", index=False)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic/bank-additional-full.csv")
    parser.add_argument("--rows", type=int, default=3000)
    args = parser.parse_args()
    print(f"Saved {save_synthetic_csv(args.out, args.rows)}")
