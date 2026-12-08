import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from forest_fire_analysis.data_loader import load_data

sns.set_theme(style="whitegrid")

ROOT_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = ROOT_DIR / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

def compare_area_groups(df):
    # Compare with zero and positive areas

    df = df.copy()
    df["area_group"] = np.where(
        df["area"] > 0, 
        "Positive area",
        "Zero area"
    )

    print("\n========== AREA GROUP COMPARISON ==========")

    print(
        df.groupby("area_group", observed=True)["area"]
        .agg(["count", "mean", "median", "std"])
    )

    features = ["temp", "RH", "wind", "rain", "FFMC", "DMC", "DC", "ISI"]

    print("\nEnvironmental feature averages:")

    print(
        df.groupby("area_group", observed=True)[features]
        .mean()
        .T
    )

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))

    for feature, ax in zip(features, axes.flatten()):
        sns.boxplot(
            data=df,
            x="area_group",
            y=feature,
            ax=ax
        )

        ax.set_title(f"{feature} by Area Group")
        ax.set_xlabel("")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "area_group_comparison.png", dpi=300)
    plt.close()

def analyze_positive_area(df):
    # Analyze only the observations with positive burned area.

    positive = df[df["area"] > 0].copy()

    print("\n========== POSITIVE AREA ANALYSIS ==========")

    print(f"Positive-area observations: {len(positive)}")
    print("\nPositive-area statistics:")
    print(positive["area"].describe())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        positive["area"],
        bins=30,
        ax=axes[0]
    )

    axes[0].set_title("Positive Burned Area")
    axes[0].set_xlabel("Area (hectares)")

    sns.histplot(
        np.log1p(positive["area"]),
        bins=30,
        ax=axes[1]
    )

    axes[1].set_title("Log-Transformed Positive Burned Area")
    axes[1].set_xlabel("log(1 + area)")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "positive_area_distribution.png", dpi=300)
    plt.close()

def analyze_monthly_patterns(df):
    # Anayze burned area patterns across months.

    monthly = df.groupby("month").agg(
        observations=("area", "size"),
        positive_area_count=("area", lambda x: (x > 0).sum()),
        mean_area=("area", "mean")
    )

    monthly["positive_area_rate"] = (
        monthly["positive_area_count"] / monthly["observations"]
    )

    print("\n========== MONTHLY PATTERNS ==========")
    print(monthly)

    month_order = [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    ]

    monthly = monthly.reindex(month_order)

    plt.figure(figsize=(12, 5))

    sns.barplot(
        x=monthly.index,
        y=monthly["positive_area_rate"]
    )

    plt.title("Proportion of Positive-Area Observations by Month")
    plt.xlabel("Month")
    plt.ylabel("Positive-Area Rate")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "monthly_patterns.png", dpi=300)
    plt.close()

def analyze_rank_correlations(df):
    # anayze monotonic relationships using Spearman correlation.

    numerical = df.select_dtypes(include="number")

    correlation = numerical.corr(method="spearman")["area"]

    print("\n========== SPEARMAN CORRELATION ==========")
    print(correlation.sort_values(ascending=False))

def run_analysis():
    df = load_data()
    analyze_positive_area(df)
    analyze_monthly_patterns(df)
    analyze_rank_correlations(df)

    print("\nTarget analysis complete!")

if __name__ == "__main__":
    run_analysis()
