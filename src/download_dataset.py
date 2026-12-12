
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_PATH = RAW_DATA_DIR / "ames_housing.csv"


def download_dataset():
    """Download Ames Housing data from OpenML and save it as CSV."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Ames Housing dataset...")
    print("Source: OpenML dataset ID 42165")

    housing = fetch_openml(
        data_id=42165,
        as_frame=True,
        target_column="SalePrice"
    )

    # Combine features and target into one DataFrame
    if housing.frame is not None and "SalePrice" in housing.frame.columns:
        df = housing.frame.copy()
    else:
        df = housing.data.copy()
        df["SalePrice"] = housing.target

    # Save original dataset without modifying its values
    df.to_csv(DATASET_PATH, index=False)

    print("\nDownload completed successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Saved location: {DATASET_PATH}")


if __name__ == "__main__":
    download_dataset()
