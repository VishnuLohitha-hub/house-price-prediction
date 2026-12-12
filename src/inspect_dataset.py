
from pathlib import Path

import pandas as pd


# Locate the dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "ames_housing.csv"
)


def inspect_dataset():
    """Display a complete initial overview of the housing dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run download_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)

    print("\n" + "=" * 55)
    print("AMES HOUSING DATASET - INITIAL INSPECTION")
    print("=" * 55)

    print("\n1. DATASET DIMENSIONS")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. FIRST FIVE RECORDS")
    print(df.head())

    print("\n3. LAST FIVE RECORDS")
    print(df.tail())

    print("\n4. COLUMN NAMES")
    print(df.columns.tolist())

    print("\n5. DATA TYPES")
    print(df.dtypes)

    print("\n6. DATASET INFORMATION")
    df.info()

    print("\n7. NUMERICAL SUMMARY")
    print(df.describe().T)

    print("\n8. MISSING VALUES")
    missing = df.isnull().sum()
    print(missing[missing > 0].sort_values(ascending=False))

    print("\n9. DUPLICATE RECORDS")
    print(df.duplicated().sum())

    print("\n10. TARGET VARIABLE")
    print(df["SalePrice"].describe())

    print("\n" + "=" * 55)
    print("INITIAL INSPECTION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    inspect_dataset()
