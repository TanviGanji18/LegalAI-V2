
"""
train_test_split.py

Creates independent training, validation and
testing datasets with stratified sampling.

No tokenizer or preprocessing model is fitted here.
"""

import json

import pandas as pd

from sklearn.model_selection import train_test_split

from config import (
    RANDOM_STATE,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE,
    LABEL_COLUMN,
    GROUP_COLUMN,
    CLASS_NAMES,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    TEST_DATA_PATH,
    OUTPUT_DIR,
    create_directories
)

from data_loader import load_data


def split_data():

    create_directories()

    df = load_data()

    print("=" * 60)
    print("LEGAL AI - DATASET SPLITTING")
    print("=" * 60)

    print("\nTotal cleaned records:", len(df))

    # Validate split ratios
    total_ratio = (
        TRAIN_SIZE + VAL_SIZE + TEST_SIZE
    )

    if abs(total_ratio - 1.0) > 1e-8:

        raise ValueError(
            "Dataset split ratios must sum to 1."
        )

    # ======================================
    # STEP 1: TRAIN AND TEMPORARY DATASETS
    # ======================================

    train_df, temp_df = train_test_split(

        df,

        test_size=VAL_SIZE + TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=df[LABEL_COLUMN]

    )

    # ======================================
    # STEP 2: VALIDATION AND TEST DATASETS
    # ======================================

    relative_test_size = (
        TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    )

    val_df, test_df = train_test_split(

        temp_df,

        test_size=relative_test_size,

        random_state=RANDOM_STATE,

        stratify=temp_df[LABEL_COLUMN]

    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # ======================================
    # STEP 3: CHECK DATA LEAKAGE
    # ======================================

    train_groups = set(train_df[GROUP_COLUMN])
    val_groups = set(val_df[GROUP_COLUMN])
    test_groups = set(test_df[GROUP_COLUMN])

    train_val_overlap = (
        train_groups & val_groups
    )

    train_test_overlap = (
        train_groups & test_groups
    )

    val_test_overlap = (
        val_groups & test_groups
    )

    print("\n1. DATA LEAKAGE CHECK")

    print(
        "Training-Validation overlap:",
        len(train_val_overlap)
    )

    print(
        "Training-Testing overlap:",
        len(train_test_overlap)
    )

    print(
        "Validation-Testing overlap:",
        len(val_test_overlap)
    )

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):

        raise ValueError(
            "Data leakage detected between datasets."
        )

    # Check total record count
    total_split_records = (
        len(train_df)
        + len(val_df)
        + len(test_df)
    )

    if total_split_records != len(df):

        raise ValueError(
            "Dataset record count mismatch."
        )

    # Check that all classes exist in each split
    for name, dataset in [

        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)

    ]:

        missing_classes = (
            set(CLASS_NAMES)
            - set(dataset[LABEL_COLUMN])
        )

        if missing_classes:

            raise ValueError(
                f"{name} dataset is missing "
                f"classes: {missing_classes}"
            )

    print("All split validation checks passed.")

    # ======================================
    # STEP 4: SAVE DATASETS
    # ======================================

    train_df.to_csv(
        TRAIN_DATA_PATH,
        index=False
    )

    val_df.to_csv(
        VAL_DATA_PATH,
        index=False
    )

    test_df.to_csv(
        TEST_DATA_PATH,
        index=False
    )

    # ======================================
    # STEP 5: DATASET DISTRIBUTION
    # ======================================

    print("\n2. DATASET SPLIT SUMMARY")

    print(
        f"Training records: {len(train_df)} "
        f"({len(train_df) / len(df):.2%})"
    )

    print(
        f"Validation records: {len(val_df)} "
        f"({len(val_df) / len(df):.2%})"
    )

    print(
        f"Testing records: {len(test_df)} "
        f"({len(test_df) / len(df):.2%})"
    )

    # ======================================
    # STEP 6: CLASS DISTRIBUTION
    # ======================================

    distribution = pd.DataFrame({

        "total":
            df[LABEL_COLUMN].value_counts(),

        "training":
            train_df[LABEL_COLUMN].value_counts(),

        "validation":
            val_df[LABEL_COLUMN].value_counts(),

        "testing":
            test_df[LABEL_COLUMN].value_counts()

    }).fillna(0).astype(int)

    distribution = distribution.reindex(
        CLASS_NAMES
    )

    print("\n3. CLASS DISTRIBUTION")

    print(distribution.to_string())

    distribution.to_csv(
        OUTPUT_DIR / "split_class_distribution.csv"
    )

    # ======================================
    # STEP 7: MAJORITY CLASS BASELINE
    # ======================================

    majority_class = (
        train_df[LABEL_COLUMN]
        .value_counts()
        .idxmax()
    )

    test_baseline = (
        test_df[LABEL_COLUMN] == majority_class
    ).mean()

    print("\n4. MAJORITY CLASS BASELINE")

    print("Majority class:", majority_class)

    print(
        f"Test baseline accuracy: "
        f"{test_baseline:.2%}"
    )

    # ======================================
    # STEP 8: SAVE SPLIT REPORT
    # ======================================

    summary = {

        "random_state": RANDOM_STATE,

        "total_records": int(len(df)),

        "training_records": int(len(train_df)),

        "validation_records": int(len(val_df)),

        "testing_records": int(len(test_df)),

        "number_of_classes": len(CLASS_NAMES),

        "majority_class": majority_class,

        "majority_test_accuracy": float(
            test_baseline
        ),

        "train_validation_overlap": 0,

        "train_test_overlap": 0,

        "validation_test_overlap": 0

    }

    with open(

        OUTPUT_DIR / "split_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("DATASET SPLITTING COMPLETED")
    print("=" * 60)

    print("\nTraining dataset:", TRAIN_DATA_PATH)
    print("Validation dataset:", VAL_DATA_PATH)
    print("Testing dataset:", TEST_DATA_PATH)

    print("\nReports saved to:", OUTPUT_DIR)

    return train_df, val_df, test_df


if __name__ == "__main__":

    split_data()
