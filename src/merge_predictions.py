from pathlib import Path
import pandas as pd
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"

face_df = pd.read_csv(
    OUTPUT_DIR / "predictions.csv"
)

classifier_df = pd.read_csv(
    OUTPUT_DIR / "classifier_predictions.csv"
)

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

merged = pd.merge(
    face_df,
    classifier_df,
    on="id",
    how="outer"
)

video_df = pd.read_csv(
    OUTPUT_DIR / "video_predictions.csv"
)

video_df["id"] = "video"

final_df = pd.concat(
    [merged, video_df],
    ignore_index=True,
    sort=False
)

final_df.to_csv(
    OUTPUT_DIR / "final_predictions.csv",
    index=False
)
final_df["run_id"] = run_id

print(final_df.head())