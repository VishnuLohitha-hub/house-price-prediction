
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "ames_housing.csv"

PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


# --------------------------------------------------
# VISUALIZATION SETTINGS
# --------------------------------------------------

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():
    """Load the original housing dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run download_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)

    if "SalePrice" not in df.columns:
        raise ValueError("Target column SalePrice is missing.")

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 1. SALE PRICE DISTRIBUTION
# --------------------------------------------------

def analyze_price_distribution(df):

    plt.figure()

    sns.histplot(
        data=df,
        x="SalePrice",
        bins=40,
        kde=True
    )

    plt.title("Distribution of House Sale Prices")
    plt.xlabel("Sale Price (USD)")
    plt.ylabel("Number of Houses")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "price_distribution.png")

    plt.close()

    print("Price distribution chart saved.")


# --------------------------------------------------
# 2. LIVING AREA VS SALE PRICE
# --------------------------------------------------

def analyze_area_relationship(df):

    plt.figure()

    sns.scatterplot(
        data=df,
        x="GrLivArea",
        y="SalePrice",
        alpha=0.7
    )

    plt.title("Living Area vs House Sale Price")
    plt.xlabel("Above Ground Living Area (sq ft)")
    plt.ylabel("Sale Price (USD)")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "area_vs_price.png")

    plt.close()

    print("Area relationship chart saved.")


# --------------------------------------------------
# 3. SALE PRICE BY OVERALL QUALITY
# --------------------------------------------------

def analyze_quality_relationship(df):

    plt.figure()

    sns.boxplot(
        data=df,
        x="OverallQual",
        y="SalePrice"
    )

    plt.title("House Quality vs Sale Price")
    plt.xlabel("Overall Material and Finish Quality")
    plt.ylabel("Sale Price (USD)")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "quality_vs_price.png")

    plt.close()

    print("Quality relationship chart saved.")


# --------------------------------------------------
# 4. CORRELATION HEATMAP
# --------------------------------------------------

def analyze_correlations(df):

    numeric_df = df.select_dtypes(include="number")

    correlations = numeric_df.corr(numeric_only=True)

    target_corr = (
        correlations["SalePrice"]
        .drop("SalePrice")
        .sort_values(key=abs, ascending=False)
    )

    top_features = target_corr.head(10).index.tolist()

    selected_features = top_features + ["SalePrice"]

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        correlations.loc[selected_features, selected_features],
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Correlation Heatmap of Important Numerical Features")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "correlation_heatmap.png")

    plt.close()

    target_corr.rename("correlation_with_saleprice").to_csv(
        REPORT_DIR / "feature_correlations.csv",
        header=True
    )

    print("\nTop numerical correlations with SalePrice:")
    print(target_corr.head(10))

    print("Correlation heatmap saved.")


# --------------------------------------------------
# 5. NEIGHBORHOOD ANALYSIS
# --------------------------------------------------

def analyze_neighborhoods(df):

    neighborhood_summary = (
        df.groupby("Neighborhood", observed=True)
        .agg(
            average_price=("SalePrice", "mean"),
            median_price=("SalePrice", "median"),
            house_count=("SalePrice", "count")
        )
        .sort_values("average_price", ascending=False)
        .round(2)
    )

    neighborhood_summary.to_csv(
        REPORT_DIR / "neighborhood_analysis.csv"
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=neighborhood_summary.reset_index(),
        x="average_price",
        y="Neighborhood"
    )

    plt.title("Average House Sale Price by Neighborhood")
    plt.xlabel("Average Sale Price (USD)")
    plt.ylabel("Neighborhood")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "neighborhood_prices.png")

    plt.close()

    print("\nNeighborhood analysis:")
    print(neighborhood_summary.head(10))

    print("Neighborhood chart saved.")


# --------------------------------------------------
# 6. MISSING VALUE ANALYSIS
# --------------------------------------------------

def analyze_missing_values(df):

    missing = (
        df.isnull()
        .sum()
        .sort_values(ascending=False)
    )

    missing = missing[missing > 0]

    missing_report = pd.DataFrame({
        "missing_count": missing,
        "missing_percentage": (
            missing / len(df) * 100
        ).round(2)
    })

    missing_report.to_csv(
        REPORT_DIR / "missing_values_analysis.csv"
    )

    if not missing.empty:

        plt.figure(figsize=(12, 8))

        sns.barplot(
            x=missing_report["missing_percentage"].values[:15],
            y=missing_report.index[:15]
        )

        plt.title("Top 15 Features with Missing Values")
        plt.xlabel("Missing Values (%)")
        plt.ylabel("Features")

        plt.tight_layout()

        plt.savefig(PLOT_DIR / "missing_values.png")

        plt.close()

    print("\nTop missing-value features:")
    print(missing_report.head(15))

    print("Missing-value analysis saved.")


# --------------------------------------------------
# 7. OUTLIER EXPLORATION
# --------------------------------------------------

def analyze_outliers(df):

    columns = ["SalePrice", "GrLivArea", "LotArea"]

    results = []

    for column in columns:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outlier_count = (
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ).sum()

        results.append({
            "feature": column,
            "lower_limit": round(lower_limit, 2),
            "upper_limit": round(upper_limit, 2),
            "outlier_count": int(outlier_count)
        })

    outlier_report = pd.DataFrame(results)

    outlier_report.to_csv(
        REPORT_DIR / "outlier_analysis.csv",
        index=False
    )

    print("\nOutlier analysis:")
    print(outlier_report.to_string(index=False))

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df[columns]
    )

    plt.title("Outlier Exploration of Selected Features")
    plt.ylabel("Feature Value")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "outlier_boxplots.png")

    plt.close()

    print("Outlier analysis saved.")


# --------------------------------------------------
# MAIN EDA PIPELINE
# --------------------------------------------------

def run_eda():

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("\nStarting Exploratory Data Analysis...\n")

    analyze_price_distribution(df)

    analyze_area_relationship(df)

    analyze_quality_relationship(df)

    analyze_correlations(df)

    analyze_neighborhoods(df)

    analyze_missing_values(df)

    analyze_outliers(df)

    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS COMPLETED!")
    print("=" * 50)

    print("\nCharts saved in:", PLOT_DIR)
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    run_eda()
