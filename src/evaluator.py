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
    / "predictions.csv"
)


def evaluate():

    df = pd.read_csv(
        PREDICTIONS_FILE
    )

    y_true = df["actual_face_label"]

    y_pred = df["predicted_face_label"]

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
                    y_pred
                ),

            "recall":
                recall_score(
                    y_true,
                    y_pred
                ),

            "f1":
                f1_score(
                    y_true,
                    y_pred
                )
        }
    ])

    output_file = (
        BASE_DIR
        / "outputs"
        / "metrics.csv"
    )

    metrics.to_csv(
        output_file,
        index=False
    )

    print(metrics)


if __name__ == "__main__":
    evaluate()