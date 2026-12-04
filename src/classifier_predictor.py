from pathlib import Path

import pandas as pd

from src.classifier import classify_cat


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

SOURCES_FILE = BASE_DIR / "sources.csv"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def run_classifier():

    df = pd.read_csv(
        SOURCES_FILE
    )

    predictions = []

    for _, row in df.iterrows():

        if row["type"] != "image":
            continue

        image_id = row["id"]

        image_path = (
            RAW_DIR
            / f"{image_id}.jpg"
        )

        result = classify_cat(
            image_path
        )

        predictions.append({
            "id": image_id,
            "actual_class_label":
                row["class_label"],
            "class_name":
                result["class_name"],
            "class_score":
                result["class_score"],
            "prediction":
                result["prediction"]
        })

    predictions_df = pd.DataFrame(
        predictions
    )

    output_file = (
        OUTPUT_DIR
        / "classifier_predictions.csv"
    )

    predictions_df.to_csv(
        output_file,
        index=False
    )

    print(
        predictions_df
    )


if __name__ == "__main__":
    run_classifier()