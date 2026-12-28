"""Print a short data-quality profile of the UNSW-NB15 training and test files."""

import pandas as pd

from src.preprocess import RAW_DIR


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> None:
    train_df = pd.read_csv(RAW_DIR / "UNSW_NB15_training-set.csv")
    test_df = pd.read_csv(RAW_DIR / "UNSW_NB15_testing-set.csv")

    section("Shape and duplicates")
    for name, frame in (("Training", train_df), ("Testing", test_df)):
        print(f"{name}: {frame.shape[0]:,} rows, {frame.shape[1]} columns, {frame.duplicated().sum():,} duplicates")

    section("Missing values")
    missing = train_df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "None")

    section("Label share (%)")
    print((train_df["label"].value_counts(normalize=True) * 100).round(2).to_string())

    section("Attack categories")
    print(train_df["attack_cat"].value_counts(dropna=False).to_string())

    section("Numeric summary")
    print(train_df.describe().T.to_string())


if __name__ == "__main__":
    main()
