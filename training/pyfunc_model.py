"""Load a CatBoost artifact and score an already enriched feature frame."""

import mlflow.pyfunc
import pandas as pd
from catboost import CatBoostClassifier


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    """Return the model score for the fraud class."""

    def load_context(self, context):
        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.model.predict_proba(model_input)[:, 1]
