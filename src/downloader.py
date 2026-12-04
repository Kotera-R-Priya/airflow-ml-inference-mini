from pathlib import Path

import pandas as pd
import requests
import urllib3


BASE_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = BASE_DIR / "sources.csv"

RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def download_files():

    df = pd.read_csv(CSV_FILE)

    print(df)

    for _, row in df.iterrows():

        item_id = row["id"]
        url = row["url"]

        output_file = RAW_DIR / f"{item_id}.jpg"

        print(f"\nDownloading: {url}")

        urllib3.disable_warnings()

        item_type = row["type"]

        if item_type == "video" and not url.startswith("http"):
            print(
                f"Skipping local video: {url}"
            )

            continue

        response = requests.get(
            url,
            timeout=30,
            verify=False
        )

        try:

            response.raise_for_status()

            with open(output_file, "wb") as f:
                f.write(response.content)

            print(f"Saved: {output_file}")

        except Exception as e:

            print(f"Failed to download {url}")

            print(e)


if __name__ == "__main__":
    download_files()