from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFIER_FILE = (
    BASE_DIR
    / "outputs"
    / "classifier_predictions.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "threshold_metrics.csv"
)


def evaluate_thresholds():

    df = pd.read_csv(
        CLASSIFIER_FILE
    )

    y_true = df["actual_class_label"]

    results = []

    thresholds = [
        0.01,
        0.02,
        0.03,
        0.05,
        0.1,
        0.2,
        0.3,
        0.5,
        0.9
    ]

    for threshold in thresholds:

        y_pred = (
            df["class_score"]
            >= threshold
        ).astype(int)

        results.append({
            "threshold": threshold,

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
        })

    metrics_df = pd.DataFrame(
        results
    )

    metrics_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(metrics_df)

    print(
        f"\nSaved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    evaluate_thresholds()