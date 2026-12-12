
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "ames_housing.csv"

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_PATH = REPORT_DIR / "dataset_summary.csv"


def generate_summary():
    """Generate a column-level dataset summary."""

    df = pd.read_csv(DATASET_PATH)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame({
        "column_name": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "non_null_count": df.notnull().sum().values,
        "missing_count": df.isnull().sum().values,
        "missing_percentage": (
            df.isnull().mean().values * 100
        ).round(2),
        "unique_values": df.nunique().values
    })

    summary.to_csv(REPORT_PATH, index=False)

    print("DATASET SUMMARY REPORT")
    print("-" * 40)
    print(summary.to_string(index=False))
    print("\nReport saved to:", REPORT_PATH)


if __name__ == "__main__":
    generate_summary()
