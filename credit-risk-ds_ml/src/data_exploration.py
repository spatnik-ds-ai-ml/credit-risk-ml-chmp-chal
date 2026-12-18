"""Exploratory analysis of the UCI Credit Card Default dataset."""

from pathlib import Path
import pandas as pd


def explore_data():

    # Step 1: Load dataset
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "credit_card_default.csv"
    )

    df = pd.read_csv(data_path)

    # Step 2: Display dataset dimensions
    print("\n=== DATASET DIMENSIONS ===")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # Step 3: Display column names
    print("\n=== COLUMN NAMES ===")
    print(df.columns.tolist())

    # Step 4: Display first five observations
    print("\n=== FIRST FIVE ROWS ===")
    print(df.head().to_string())

    # Step 5: Check missing values
    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum().to_string())

    # Step 6: Check duplicate observations
    print("\n=== DUPLICATE ROWS ===")
    print(df.duplicated().sum())

    # Step 7: Identify target variable
    possible_targets = [
        "Y",
        "default.payment.next.month",
        "default payment next month"
    ]

    target = next(
        (col for col in possible_targets if col in df.columns),
        None
    )

    if target is None:
        print("\nTarget not automatically identified.")
        print("Check the column names above.")
        return

    # Step 8: Examine target distribution
    print("\n=== TARGET DISTRIBUTION ===")
    print(df[target].value_counts().to_string())

    print("\n=== DEFAULT RATE ===")
    print(f"{df[target].mean():.2%}")

    # Step 9: Display numerical summary
    print("\n=== DESCRIPTIVE STATISTICS ===")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    explore_data()
