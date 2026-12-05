
"""
data_loader.py

Loads and validates the cleaned legal dataset.
"""

import pandas as pd

from config import (
    CLEANED_DATA_PATH,
    TEXT_COLUMN,
    LABEL_COLUMN,
    GROUP_COLUMN,
    CLASS_NAMES
)


def load_data(file_path=CLEANED_DATA_PATH):

    # Check whether dataset exists
    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Run data_cleaning.py first."
        )

    # Load dataset
    df = pd.read_csv(file_path)

    required_columns = {
        "case_id",
        "case_title",
        TEXT_COLUMN,
        LABEL_COLUMN,
        GROUP_COLUMN,
        "word_count"
    }

    # Validate columns
    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Validate missing values
    if df[
        [TEXT_COLUMN, LABEL_COLUMN, GROUP_COLUMN]
    ].isnull().any().any():

        raise ValueError(
            "Dataset contains missing values."
        )

    # Validate classification labels
    invalid_labels = (
        set(df[LABEL_COLUMN]) - set(CLASS_NAMES)
    )

    if invalid_labels:

        raise ValueError(
            f"Invalid labels: {invalid_labels}"
        )

    # Ensure every expected class is present
    missing_labels = (
        set(CLASS_NAMES) - set(df[LABEL_COLUMN])
    )

    if missing_labels:

        raise ValueError(
            f"Missing categories: {missing_labels}"
        )

    # Check repeated text groups
    if df[GROUP_COLUMN].duplicated().any():

        raise ValueError(
            "Dataset contains repeated text groups."
        )

    return df


if __name__ == "__main__":

    dataset = load_data()

    print("=" * 50)
    print("LEGAL AI - DATA LOADER")
    print("=" * 50)

    print("\nDataset loaded successfully.")

    print("\nDataset shape:", dataset.shape)

    print("\nColumns:")
    print(dataset.columns.tolist())

    print("\nClass distribution:")
    print(dataset[LABEL_COLUMN].value_counts())

    print("\nMissing values:")
    print(dataset.isnull().sum())

    print("\nDataset validation successful.")
