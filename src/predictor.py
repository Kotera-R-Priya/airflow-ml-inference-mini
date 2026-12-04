from pathlib import Path

import pandas as pd

from src.face_detection import detect_face


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

SOURCES_FILE = BASE_DIR / "sources.csv"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def run_face_detection():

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

        result = detect_face(
            image_path
        )

        predictions.append({
            "id": image_id,
            "file_name": image_path.name,
            "actual_face_label":
                row["face_label"],
            "predicted_face_label":
                result["face_presence_score"],
            "face_count":
                result["face_count"]
        })

    predictions_df = pd.DataFrame(
        predictions
    )

    output_file = (
        OUTPUT_DIR
        / "predictions.csv"
    )

    predictions_df.to_csv(
        output_file,
        index=False
    )

    print(
        predictions_df
    )


if __name__ == "__main__":
    run_face_detection()