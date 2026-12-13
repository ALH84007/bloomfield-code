"""
scripts/prepare_splits.py
Append a 'split' column to alignment_index.csv and save as split_index.csv.

  train : 2021-01-01 ~ 2023-12-31
  val   : 2024-01-01 ~ 2024-06-30
  test  : 2024-07-01 ~ 2024-12-31

Run from benchmarks/ root:
  python scripts/prepare_splits.py
"""
import os
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))))

ALIGN_CSV = DATA_ROOT / "alignment_index.csv"
OUT_CSV   = DATA_ROOT / "split_index.csv"

SPLITS = {
    "train": ("2021-01-01", "2023-12-31"),
    "val":   ("2024-01-01", "2024-06-30"),
    "test":  ("2024-07-01", "2024-12-31"),
}


def label_split(date: pd.Timestamp) -> str:
    for name, (start, end) in SPLITS.items():
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return name
    return "exclude"


def main() -> None:
    df = pd.read_csv(ALIGN_CSV)
    df["scene_date"] = pd.to_datetime(
        df["scene_time_beijing"].astype(str).str[:8], format="%Y%m%d"
    )
    df["split"] = df["scene_date"].map(label_split)
    df.drop(columns=["scene_date"], inplace=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved {len(df):,} rows → {OUT_CSV}")
    print(df["split"].value_counts().to_string())
    print("\nTest pairs per station:")
    print(df[df["split"] == "test"]["station_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
