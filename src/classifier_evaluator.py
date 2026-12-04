from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTIONS_FILE = (
    BASE_DIR
    / "outputs"
    / "classifier_predictions.csv"
)

df = pd.read_csv(
    PREDICTIONS_FILE
)

y_true = df["actual_class_label"]

y_pred = df["prediction"]

metrics = pd.DataFrame([
    {
        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),
        "precision":
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),
        "recall":
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),
        "f1":
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
    }
])

print(metrics)

metrics.to_csv(
    BASE_DIR
    / "outputs"
    / "classifier_metrics.csv",
    index=False
)