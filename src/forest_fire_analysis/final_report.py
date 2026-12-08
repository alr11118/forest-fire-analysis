from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from forest_fire_analysis.data_loader import load_data


OUTPUT_DIR = Path.cwd() / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"

def plot_predictions():
    path = OUTPUT_DIR / "oof_predictions.csv"

    if not path.exists():
        print("Skipping prediction plot: predictions file not found.")
        return

    df = pd.read_csv(path)

    plt.figure(figsize=(8, 6))
    plt.scatter(
        df["actual_area"],
        df["predicted_area"],
        alpha=0.55
    )

    limit = max(
        df["actual_area"].max(),
        df["predicted_area"].max()
    )

    plt.plot([0, limit], [0, limit], "--")

    plt.xlabel("Actual burned area (hectares)")
    plt.ylabel("Predicted burned area (hectares)")
    plt.title("Actual vs. Predicted Burned Area")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "actual_vs_predicted.png", dpi=200)
    plt.close()

def plot_model_comparison():
    path = OUTPUT_DIR / "model_comparison.csv"

    if not path.exists():
        print("Skipping model comparison: results file not found.")
        return

    df = pd.read_csv(path).sort_values("MAE")

    plt.figure(figsize=(9, 5))
    plt.barh(df["Model"], df["MAE"])

    plt.xlabel("Mean Absolute Error (hectares)")
    plt.title("Model Performance Comparison")
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "model_comparison.png", dpi=200)
    plt.close()

def plot_monthly_patterns():
    df = load_data()

    monthly = df.groupby("month")["area"].mean()

    month_order = [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    ]

    monthly = monthly.reindex(month_order)

    plt.figure(figsize=(9, 5))
    plt.bar(monthly.index, monthly.values)

    plt.xlabel("Month")
    plt.ylabel("Mean burned area (hectares)")
    plt.title("Average Recorded Burned Area by Month")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "monthly_burned_area.png", dpi=200)
    plt.close()

def generate_summary():
    results_path = OUTPUT_DIR / "model_comparison.csv"

    if not results_path.exists():
        print("Cannot generate summary: model results not found.")
        return

    results = pd.read_csv(results_path)
    best = results.loc[results["MAE"].idxmin()]

    summary = f"""# Forest Fire Analysis - Results Summary

## Dataset

- Observations: 517
- Features: 12
- Target: Burned area (hectares)

## Best Model

- Model: {best['Model']}
- MAE: {best['MAE']:.3f}
- RMSE: {best['RMSE']:.3f}
- R²: {best['R2']:.3f}

## Conclusion

The evaluated models did not meaningfully outperform
the baseline model. The available environmental and
geographic features have limited predictive power for
burned area in this dataset.

This project predicts burned area for recorded fire
incidents, not the likelihood of a wildfire starting.
"""

    (OUTPUT_DIR / "results_summary.md").write_text(summary)

    print("\n" + summary)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGenerating final visualizations...")

    plot_predictions()
    plot_model_comparison()
    plot_monthly_patterns()
    generate_summary()

    print(f"\nReports saved to: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
