from forest_fire_analysis.data_loader import load_data, validate_data
from forest_fire_analysis.exploration import run_exploration
from forest_fire_analysis.target_analysis import run_analysis
from forest_fire_analysis.train import run_experiments
#from forest_fire_analysis.final_report import main as generate_final_report


def main():
    print("=" * 55)
    print("          FOREST FIRE ANALYSIS PROJECT")
    print("=" * 55)

    print("\n[1/5] Loading and validating dataset...")
    df = load_data()
    validate_data(df)
    print(f"Loaded {len(df)} observations.")

    print("\n[2/5] Running exploratory data analysis...")
    run_exploration()

    print("\n[3/5] Analyzing burned-area patterns...")
    run_analysis()

    print("\n[4/5] Training and evaluating machine learning models...")
    run_experiments()

    print("\n[5/5] Generating final reports and visualizations...")
    #generate_final_report()

    print("\n" + "=" * 55)
    print("             PROJECT COMPLETED!")
    print("=" * 55)
    print("\nCheck the outputs/ directory for results and plots.")

if __name__ == "__main__":
    main()
