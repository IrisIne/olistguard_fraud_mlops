"""Read customer features from Redis through Feast and score a Champion model."""

import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore

from training.train_optuna import FEATURE_COLS


def score_customer(customer_id):
    store = FeatureStore(repo_path=str(Path(__file__).resolve().parents[1] / "feature_store"))
    response = store.get_online_features(
        features=[f"customer_activity_features:{name}" for name in FEATURE_COLS],
        entity_rows=[{"customer_id": customer_id}],
    ).to_dict()
    frame = pd.DataFrame({name: response[name] for name in FEATURE_COLS})
    if frame.isna().any().any():
        raise ValueError(f"Для customer_id={customer_id} отсутствуют опубликованные признаки.")
    frame = frame.astype("float64")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model = mlflow.pyfunc.load_model("models:/OlistGuard_FraudClassifier@Champion")
    return float(model.predict(frame)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("customer_id")
    print(score_customer(parser.parse_args().customer_id))
