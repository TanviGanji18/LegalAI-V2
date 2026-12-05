
"""
data_cleaning.py

Creates a cleaned dataset for single-label
legal citation treatment classification.

The original dataset remains unchanged.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "legal_text_classification.csv"
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "outputs" / "data_cleaning"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


EXPECTED_LABELS = {
    "affirmed",
    "applied",
    "approved",
    "cited",
    "considered",
    "discussed",
    "distinguished",
    "followed",
    "referred to",
    "related"
}


def normalize_text(text):

    return " ".join(str(text).lower().split())


def generate_text_group(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def clean_dataset():

    print("=" * 60)
    print("LEGAL AI - DATASET CLEANING")
    print("=" * 60)

    # 1. Load original dataset
    df = pd.read_csv(DATA_PATH)

    original_count = len(df)

    required_columns = {
        "case_id",
        "case_outcome",
        "case_title",
        "case_text"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\n1. ORIGINAL DATASET")
    print("Original records:", original_count)

    # 2. Remove missing text and labels
    print("\n2. MISSING VALUE HANDLING")

    before_missing = len(df)

    df = df.dropna(
        subset=["case_text", "case_outcome"]
    ).copy()

    missing_removed = before_missing - len(df)

    print("Missing records removed:", missing_removed)

    # 3. Normalize labels and text
    print("\n3. TEXT AND LABEL NORMALIZATION")

    df["case_outcome"] = (
        df["case_outcome"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Preserve original text for model experiments
    df["case_text"] = (
        df["case_text"]
        .astype(str)
        .str.strip()
    )

    # Normalized text is used for duplicate detection
    df["normalized_text"] = (
        df["case_text"].apply(normalize_text)
    )

    before_empty = len(df)

    df = df[
        df["normalized_text"].ne("")
        & df["case_outcome"].ne("")
    ].copy()

    empty_removed = before_empty - len(df)

    print("Empty records removed:", empty_removed)

    # 4. Validate labels
    print("\n4. LABEL VALIDATION")

    invalid_mask = ~df["case_outcome"].isin(
        EXPECTED_LABELS
    )

    invalid_records = df[invalid_mask].copy()

    invalid_count = len(invalid_records)

    invalid_records.to_csv(
        OUTPUT_DIR / "invalid_labels.csv",
        index=False
    )

    df = df[~invalid_mask].copy()

    print("Invalid label records:", invalid_count)

    before_distribution = (
        df["case_outcome"].value_counts()
    )

    # 5. Generate text group identifiers
    df["text_group"] = (
        df["normalized_text"]
        .apply(generate_text_group)
    )

    # 6. Identify conflicting labels
    print("\n5. CONFLICTING LABEL HANDLING")

    group_label_counts = df.groupby(
        "text_group"
    )["case_outcome"].nunique()

    conflict_groups = group_label_counts[
        group_label_counts > 1
    ].index

    conflict_mask = df["text_group"].isin(
        conflict_groups
    )

    conflict_records = df[conflict_mask].copy()

    conflict_count = len(conflict_records)

    # Preserve ambiguous records for investigation
    conflict_records.to_csv(
        PROCESSED_DIR / "ambiguous_records.csv",
        index=False
    )

    print(
        "Unique conflicting text groups:",
        len(conflict_groups)
    )

    print(
        "Records isolated for investigation:",
        conflict_count
    )

    # Exclude ambiguous texts from the initial
    # single-label classification experiment
    df = df[~conflict_mask].copy()

    # 7. Remove same-text, same-label duplicates
    print("\n6. DUPLICATE HANDLING")

    before_duplicates = len(df)

    duplicate_mask = df.duplicated(
        subset=["text_group", "case_outcome"],
        keep="first"
    )

    duplicate_records = df[duplicate_mask].copy()

    duplicate_records.to_csv(
        PROCESSED_DIR / "duplicate_records.csv",
        index=False
    )

    df = df[~duplicate_mask].copy()

    duplicates_removed = (
        before_duplicates - len(df)
    )

    print(
        "Same-text, same-label duplicates removed:",
        duplicates_removed
    )

    # 8. Calculate word counts
    df["word_count"] = (
        df["normalized_text"]
        .str.split()
        .str.len()
    )

    # 9. Validate cleaned dataset
    print("\n7. FINAL DATASET VALIDATION")

    assert df["case_text"].notna().all()

    assert df["case_outcome"].isin(
        EXPECTED_LABELS
    ).all()

    assert not df["text_group"].duplicated().any()

    remaining_labels = set(df["case_outcome"])

    missing_labels = (
        EXPECTED_LABELS - remaining_labels
    )

    if missing_labels:
        print(
            "WARNING: Missing categories:",
            missing_labels
        )

    print("Missing texts:", df["case_text"].isna().sum())

    print(
        "Repeated text groups:",
        df["text_group"].duplicated().sum()
    )

    print(
        "Remaining categories:",
        df["case_outcome"].nunique()
    )

    # 10. Save cleaned dataset
    df = df[
        [
            "case_id",
            "case_title",
            "case_text",
            "case_outcome",
            "text_group",
            "word_count"
        ]
    ].reset_index(drop=True)

    cleaned_path = (
        PROCESSED_DIR / "cleaned_legal_text.csv"
    )

    df.to_csv(cleaned_path, index=False)

    # 11. Compare class distribution
    print("\n8. CLASS DISTRIBUTION COMPARISON")

    after_distribution = (
        df["case_outcome"].value_counts()
    )

    comparison = pd.DataFrame({
        "before_cleaning": before_distribution,
        "after_cleaning": after_distribution
    }).fillna(0).astype(int)

    comparison["removed"] = (
        comparison["before_cleaning"]
        - comparison["after_cleaning"]
    )

    comparison["retained_percentage"] = (
        comparison["after_cleaning"]
        / comparison["before_cleaning"]
        * 100
    ).round(2)

    print(comparison)

    comparison.to_csv(
        OUTPUT_DIR / "class_distribution_comparison.csv"
    )

    # 12. Generate visualization
    plot_data = (
        comparison[
            ["before_cleaning", "after_cleaning"]
        ]
        .reset_index()
        .melt(
            id_vars="case_outcome",
            var_name="dataset",
            value_name="records"
        )
    )

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=plot_data,
        x="case_outcome",
        y="records",
        hue="dataset"
    )

    plt.title("Class Distribution Before and After Cleaning")
    plt.xlabel("Citation Treatment Category")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution_comparison.png",
        dpi=300
    )

    plt.close()

    # 13. Final cleaning summary
    final_count = len(df)

    majority_baseline = (
        after_distribution.max() / final_count
    )

    summary = {
        "original_records": int(original_count),
        "missing_records_removed": int(missing_removed),
        "empty_records_removed": int(empty_removed),
        "invalid_labels_removed": int(invalid_count),
        "conflicting_text_groups": int(len(conflict_groups)),
        "ambiguous_records_isolated": int(conflict_count),
        "duplicate_records_removed": int(duplicates_removed),
        "final_records": int(final_count),
        "total_records_excluded": int(
            original_count - final_count
        ),
        "retained_percentage": round(
            final_count / original_count * 100,
            2
        ),
        "remaining_categories": int(
            df["case_outcome"].nunique()
        ),
        "majority_class_baseline": round(
            float(majority_baseline),
            4
        )
    }

    with open(
        OUTPUT_DIR / "cleaning_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n9. FINAL CLEANING SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(
        f"\nNew majority-class baseline: "
        f"{majority_baseline:.2%}"
    )

    print("\n" + "=" * 60)
    print("DATASET CLEANING COMPLETED")
    print("Cleaned dataset:", cleaned_path)
    print("Reports saved to:", OUTPUT_DIR)
    print("Original dataset remains unchanged.")
    print("=" * 60)


if __name__ == "__main__":
    clean_dataset()
