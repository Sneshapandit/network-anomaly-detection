import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "UNSW_NB15_training-set.csv"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "UNSW_NB15_testing-set.csv"


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

print("\n" + "=" * 60)
print("LOADING DATASETS")
print("=" * 60)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"Training dataset shape: {train_df.shape}")
print(f"Testing dataset shape : {test_df.shape}")


# --------------------------------------------------
# Basic information
# --------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING DATASET INFO")
print("=" * 60)

print(train_df.info())


# --------------------------------------------------
# First five rows
# --------------------------------------------------

print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)

print(train_df.head())


# --------------------------------------------------
# Column names
# --------------------------------------------------

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)

for column in train_df.columns:
    print(column)


# --------------------------------------------------
# Missing values
# --------------------------------------------------

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing_values = train_df.isnull().sum()

print(missing_values[missing_values > 0])


# --------------------------------------------------
# Duplicate records
# --------------------------------------------------

print("\n" + "=" * 60)
print("DUPLICATE RECORDS")
print("=" * 60)

print("Training duplicates:", train_df.duplicated().sum())
print("Testing duplicates :", test_df.duplicated().sum())


# --------------------------------------------------
# Target distribution
# --------------------------------------------------

print("\n" + "=" * 60)
print("TARGET DISTRIBUTION")
print("=" * 60)

print(train_df["label"].value_counts())
print("\nPercentage:")
print(train_df["label"].value_counts(normalize=True) * 100)


# --------------------------------------------------
# Attack categories
# --------------------------------------------------

print("\n" + "=" * 60)
print("ATTACK CATEGORIES")
print("=" * 60)

print(train_df["attack_cat"].value_counts(dropna=False))


# --------------------------------------------------
# Numerical columns
# --------------------------------------------------

print("\n" + "=" * 60)
print("NUMERICAL COLUMNS")
print("=" * 60)

numerical_columns = train_df.select_dtypes(
    include=["int64", "float64"]
).columns

print(list(numerical_columns))


# --------------------------------------------------
# Categorical columns
# --------------------------------------------------

print("\n" + "=" * 60)
print("CATEGORICAL COLUMNS")
print("=" * 60)

categorical_columns = train_df.select_dtypes(
    include=["object"]
).columns

print(list(categorical_columns))


# --------------------------------------------------
# Statistical summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

print(train_df.describe(include="all").T)


print("\n" + "=" * 60)
print("DATA PROFILING COMPLETE")
print("=" * 60)