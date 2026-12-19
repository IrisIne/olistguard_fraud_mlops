"""Register a logged PyFunc model and assign its Champion alias."""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient


MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "Champion", version.version)
    print(f"{MODEL_NAME} Champion={version.version}")
    return version.version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    promote_to_champion(parser.parse_args().run_id)
