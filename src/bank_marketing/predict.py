"""Load the saved model and make predictions (used by the API and by scripts)."""

import json

import joblib
import pandas as pd
import sklearn

from src.bank_marketing import config


class Predictor:
    """Wraps the saved pipeline so other code only calls predict_one()."""

    def __init__(self, model_file=None, metadata_file=None):
        model_file = model_file or config.MODEL_FILE
        metadata_file = metadata_file or config.METADATA_FILE

        # fail early with a clear message if training was not run
        if not model_file.exists():
            raise FileNotFoundError(
                f"{model_file} not found. Run: python -m src.bank_marketing.train"
            )
        self.pipeline = joblib.load(model_file)
        self.metadata = json.loads(metadata_file.read_text())

        # warn if the model was trained with a different scikit-learn version
        if self.metadata.get("sklearn_version") != sklearn.__version__:
            print(
                f"WARNING: model trained with scikit-learn {self.metadata.get('sklearn_version')}, "
                f"running {sklearn.__version__}. Retrain if you see errors."
            )
        self.threshold = self.metadata["threshold"]
        self.version = self.metadata["model_version"]

    def predict_one(self, record):
        """Predict for one customer given as a dictionary."""
        frame = pd.DataFrame([record], columns=config.INPUT_COLUMNS)
        probability = float(self.pipeline.predict_proba(frame)[0, 1])
        decision = "contact" if probability >= self.threshold else "do_not_contact"
        return {
            "probability": round(probability, 4),
            "decision": decision,
            "threshold": self.threshold,
            "model_version": self.version,
        }
