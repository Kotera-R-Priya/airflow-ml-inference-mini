from pathlib import Path
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

FRAMES_DIR = BASE_DIR / "data" / "frames"

FRAMES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

def extract_frames(
        video_path,
        num_frames=5
):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    print(
        f"Total Frames: {total_frames}"
    )

    frame_positions = np.linspace(
        0,
        total_frames - 1,
        num_frames,
        dtype=int
    )

    extracted_files = []

    for idx, frame_no in enumerate(
            frame_positions,
            start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_no
        )

        success, frame = cap.read()

        if not success:
            continue

        output_file = (
            FRAMES_DIR
            /
            f"{video_path.stem}_frame_{idx}.jpg"
        )

        cv2.imwrite(
            str(output_file),
            frame
        )

        extracted_files.append(
            output_file
        )

        print(
            f"Saved: {output_file}"
        )

    cap.release()

    return extracted_files
if __name__ == "__main__":

    video_file = (
        RAW_DIR
        / "sample.mp4"
    )

    extract_frames(
        video_file
    )
