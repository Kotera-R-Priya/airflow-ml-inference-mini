from pathlib import Path

import pandas as pd

from src.face_detection import detect_face
from src.classifier import classify_cat


BASE_DIR = Path(__file__).resolve().parent.parent

FRAMES_DIR = BASE_DIR / "data" / "frames"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def run_video_inference():

    predictions = []

    frame_files = sorted(
        FRAMES_DIR.glob("*.jpg")
    )

    for frame_file in frame_files:

        face_result = detect_face(
            frame_file
        )

        class_result = classify_cat(
            frame_file
        )

        predictions.append({
            "video_id": 7,
            "frame_name":
                frame_file.name,

            "face_presence_score":
                face_result[
                    "face_presence_score"
                ],

            "face_count":
                face_result[
                    "face_count"
                ],

            "class_name":
                class_result[
                    "class_name"
                ],

            "class_score":
                class_result[
                    "class_score"
                ],

            "prediction":
                class_result[
                    "prediction"
                ]
        })

    predictions_df = pd.DataFrame(
        predictions
    )

    output_file = (
        OUTPUT_DIR
        / "video_predictions.csv"
    )

    predictions_df.to_csv(
        output_file,
        index=False
    )

    print(
        predictions_df
    )

    print(
        f"\nSaved: {output_file}"
    )


if __name__ == "__main__":
    run_video_inference()