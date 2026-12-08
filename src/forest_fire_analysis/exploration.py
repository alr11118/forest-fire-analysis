from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from forest_fire_analysis.data_loader import load_data

ROOT_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = ROOT_DIR / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

def dataset_overview(df):
    # Prints general info about the dataset
    print("\n========== DATASET OVERVIEW ==========")

    print(f"Observations: {len(df)}")
    print(f"Features: {len(df.columns)}")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDescriptive statistics:")
    print(df.describe())

    print("\nCategorical feature distributions:")
    print("Month:\n", df["month"].value_counts())
    print("\nDay:\n", df["day"].value_counts())

def analyze_burned_area(df):
    # Analyzes the bured area

    area = df["area"]

    print("\n========== BURNED AREA ANALYSIS ==========")

    print(f"Zero-area fires: {(area == 0).sum()}")
    print(f"Percentage with zero area: {(area == 0).mean()*100:2F}%")
    print(f"Mean burned area: {area.mean():2F} hectares")
    print(f"Median burned area: {area.median():2F} hectares")
    print(f"Maximum burned area: {area.max():2F} hectares")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(area, bins=40, ax=axes[0])
    axes[0].set_title("Distribution of Burned Area")
    axes[0].set_xlabel("Burned Area (hectares)")

    sns.histplot(
        pd.Series(area).map(lambda x: __import__("numpy").log1p(x)),
        bins=40,
        ax=axes[1]
    )

    axes[1].set_title("Distribution of Log-Transformed Burned Area")
    axes[1].set_xlabel("log(1 + Burned Area)")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "burned_area_distribution.png", dpi=300)
    plt.close()

def analyze_environmental_relationships(df):
    # Visualize relationship between weather and burned area

    features = ["temp", "RH", "wind", "rain"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for feature, ax in zip(features, axes.flatten()):
        sns.scatterplot(
            data=df,
            x=feature,
            y="area",
            alpha=0.6,
            ax=ax
        )
        ax.set_title(f"{feature} vs Burned Area")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "environmental_relationships.png", dpi=300)
    plt.close()

def analyze_correlations(df):
    # MAke correlation matrix for numerical features

    numerical_df = df.select_dtypes(include="number")

    correlation = numerical_df.corr()

    print("\n========== CORRELATIONS WITH BURNED AREA ==========")
    print(correlation["area"].sort_values(ascending=False))

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2F"
    )

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "correlation_matrix.png", dpi=300)
    plt.close()

def run_exploration():
    df = load_data()

    dataset_overview(df)
    analyze_burned_area(df)
    analyze_environmental_relationships(df)
    analyze_correlations(df)

    print("\nExploration Complete!")
    print(f"Plots saved to: {PLOT_DIR}")

if __name__ == "__main__":
    run_exploration()
