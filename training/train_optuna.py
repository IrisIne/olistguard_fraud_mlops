"""Train a CatBoost fraud model and record Optuna trials in MLflow."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from feast import FeatureStore
from sklearn.metrics import average_precision_score

from training.pyfunc_model import FraudPyFuncModel


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FEATURE_COLS = [
    "prior_orders_last_7d",
    "avg_payment_value",
    "max_installments_hist",
    "credit_card_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "freight_ratio",
    "order_hour",
    "is_interstate_order",
]
EXPERIMENT_NAME = "olistguard_fraud_hpo"


def load_data():
    train_path = DATA_DIR / "train_fraud.parquet"
    test_path = DATA_DIR / "test_fraud.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Подготовьте данные командой dvc repro.")
    store = FeatureStore(repo_path=str(DATA_DIR.parent / "feature_store"))
    feature_refs = [f"customer_activity_features:{name}" for name in FEATURE_COLS]

    def historical(path):
        frame = pd.read_parquet(path)
        entities = frame[["customer_id", "order_purchase_timestamp", "is_fraud"]].rename(
            columns={"order_purchase_timestamp": "event_timestamp"}
        )
        entities["event_timestamp"] = pd.to_datetime(entities["event_timestamp"], utc=True)
        result = store.get_historical_features(entity_df=entities, features=feature_refs).to_df()
        if result[FEATURE_COLS].isna().any().any():
            raise ValueError("Feast вернул пропуски в признаках; проверьте источник и время событий.")
        return result

    train = historical(train_path)
    test = historical(test_path)
    for frame in (train, test):
        missing = set(FEATURE_COLS + ["is_fraud"]) - set(frame.columns)
        if missing:
            raise ValueError(f"В датасете отсутствуют поля: {sorted(missing)}")
        if frame["is_fraud"].nunique() != 2:
            raise ValueError("В каждой выборке должны присутствовать оба класса.")
    return train, test


def run_hpo_study(n_trials=5):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    train, test = load_data()
    x_train = train[FEATURE_COLS].fillna(0).astype("float64")
    y_train = train["is_fraud"].astype(int)
    x_test = test[FEATURE_COLS].fillna(0).astype("float64")
    y_test = test["is_fraud"].astype(int)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    iterations = 30 if os.getenv("HPO_FAST") == "1" else 300

    with mlflow.start_run(run_name="optuna_study") as parent:
        mlflow.log_params({"n_trials": n_trials, "train_rows": len(train), "test_rows": len(test)})

        def objective(trial):
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                model = CatBoostClassifier(
                    iterations=iterations,
                    scale_pos_weight=scale_pos_weight,
                    thread_count=2,
                    verbose=False,
                    **params,
                )
                model.fit(x_train, y_train)
                value = average_precision_score(y_test, model.predict_proba(x_test)[:, 1])
                mlflow.log_metric("val_pr_auc", value)
                return value

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{name}": value for name, value in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)
        model = CatBoostClassifier(
            iterations=iterations,
            scale_pos_weight=scale_pos_weight,
            thread_count=2,
            verbose=False,
            **study.best_params,
        )
        model.fit(x_train, y_train)
        with TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "candidate.cbm"
            model.save_model(str(model_path))
            mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                input_example=x_test.head(3),
                pip_requirements=["mlflow", "catboost", "pandas", "numpy"],
            )
        print(f"run_id={parent.info.run_id} val_pr_auc={study.best_value:.4f}")
        return parent.info.run_id


if __name__ == "__main__":
    run_hpo_study(int(os.getenv("N_TRIALS", "5")))
