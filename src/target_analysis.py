from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "ames_housing.csv"


def analyze_target():
    df = pd.read_csv(DATASET_PATH)
    target = df["SalePrice"]

    print("\nSALE PRICE ANALYSIS")
    print("-" * 40)
    print("Minimum:", target.min())
    print("Maximum:", target.max())
    print("Mean:", round(target.mean(), 2))
    print("Median:", target.median())
    print("Standard deviation:", round(target.std(), 2))

    print("\nFirst 10 prices:")
    print(target.head(10).to_list())


if __name__ == "__main__":
    analyze_target()