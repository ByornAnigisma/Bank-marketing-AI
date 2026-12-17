"""Training pipeline: compare models, pick the best, evaluate and save everything."""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.bank_marketing import config
from src.bank_marketing.analysis import (
    build_age_groups,
    build_cost_curve,
    build_eda_summary,
    build_gains,
    build_importance,
)
from src.bank_marketing.data import load_data, split_features_target
from src.bank_marketing.evaluate import choose_threshold, compute_metrics, save_plots
from src.bank_marketing.features import build_feature_steps
from src.bank_marketing.monitor import build_reference_stats


def get_candidate_models():
    """Return the models we want to compare (baseline first)."""
    return {
        "baseline_most_frequent": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=200,
            random_state=config.RANDOM_STATE,
        ),
    }


def make_pipeline(model):
    """Join feature steps and a model into one object."""
    return Pipeline(build_feature_steps() + [("model", model)])


def file_hash(path):
    """Short fingerprint of the data file (for reproducibility)."""
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def run_training(data_path=None, quick=False):
    """Run the whole training workflow and return the metadata dictionary."""
    data_file = data_path or config.DATA_FILE
    df = load_data(data_file)
    X, y = split_features_target(df)
    print(f"Rows: {len(df)}, positive rate: {y.mean():.3f}")

    # keep a test set that is never used for choosing the model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )

    # compare all candidates with cross-validation on the training data only
    folds = 3 if quick else config.CV_FOLDS
    comparison = {}
    for name, model in get_candidate_models().items():
        print(f"Cross-validating {name} ...")
        scores = cross_validate(
            make_pipeline(model),
            X_train,
            y_train,
            cv=folds,
            scoring=["roc_auc", "average_precision"],
        )
        comparison[name] = {
            "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_pr_auc": round(float(scores["test_average_precision"].mean()), 4),
        }
        print(f"   {comparison[name]}")

    # pick the best real model by PR-AUC (better than accuracy for rare 'yes' answers)
    real_models = {k: v for k, v in comparison.items() if not k.startswith("baseline")}
    best_name = max(real_models, key=lambda k: real_models[k]["cv_pr_auc"])
    print(f"Best model: {best_name}")

    # choose the decision threshold using out-of-fold predictions on the training data
    best_model = get_candidate_models()[best_name]
    oof_proba = cross_val_predict(
        make_pipeline(best_model), X_train, y_train, cv=folds, method="predict_proba"
    )[:, 1]
    threshold = choose_threshold(y_train, oof_proba)
    print(f"Chosen threshold: {threshold}")

    # train the final model and score it once on the untouched test set
    final_pipeline = make_pipeline(get_candidate_models()[best_name])
    final_pipeline.fit(X_train, y_train)
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold)
    print(f"Test metrics: {test_metrics}")

    # baseline test result for comparison in the report
    baseline_pipeline = make_pipeline(get_candidate_models()["baseline_most_frequent"])
    baseline_pipeline.fit(X_train, y_train)
    baseline_metrics = compute_metrics(
        y_test, baseline_pipeline.predict_proba(X_test)[:, 1], threshold
    )

    # save model, plots, metrics and monitoring reference
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, config.MODEL_FILE)
    save_plots(y_test, test_proba, threshold, config.REPORTS_DIR / "evaluation_plots.png")
    config.REFERENCE_FILE.write_text(json.dumps(build_reference_stats(X_train)))

    # extra analysis for the dashboard (EDA, importance, cost curve, gains, age groups)
    analysis = {
        "eda": build_eda_summary(df),
        "importance": build_importance(final_pipeline, X_test, y_test),
        "cost_curve": build_cost_curve(y_train, oof_proba),
        "gains": build_gains(y_test, test_proba),
        "age_groups": build_age_groups(X_test, y_test, test_proba, threshold),
    }
    config.ANALYSIS_FILE.write_text(json.dumps(analysis, indent=2))

    created = datetime.now(timezone.utc)
    metadata = {
        "model_version": created.strftime("%Y%m%d-%H%M%S"),
        "model_name": best_name,
        "created_utc": created.isoformat(),
        "threshold": threshold,
        "data_file": str(data_file),
        "data_hash": file_hash(data_file),
        "rows": int(len(df)),
        "sklearn_version": sklearn.__version__,
        "test_metrics": test_metrics,
    }
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=2))
    config.METRICS_FILE.write_text(
        json.dumps(
            {
                "cv_comparison": comparison,
                "baseline_test": baseline_metrics,
                "final_test": test_metrics,
            },
            indent=2,
        )
    )
    print(f"Saved model to {config.MODEL_FILE}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the bank marketing model")
    parser.add_argument("--data-path", default=None, help="path to bank-additional-full.csv")
    parser.add_argument("--quick", action="store_true", help="3-fold CV for a faster run")
    args = parser.parse_args()
    run_training(data_path=args.data_path, quick=args.quick)
