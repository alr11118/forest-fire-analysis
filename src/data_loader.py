import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR/ "data" / "forestfires.csv"

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    # Load the forest fire data from the CSV file

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    return df

def validate_data(df: pd.DataFrame):
    # Validate the expected structure of the dataset

    expected_columns = [
        "X", "Y", "month", "day",
        "FFMC", "DMC", "DC", "ISI",
        "temp", "RH", "wind", "rain", "area"
    ]

    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Dataset validation sucessful!")

if __name__ == "__main__":
    df = load_data()
    validate_data(df)

    print("\nDataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nDescriptive statistics:")
    print(df.describe())
    