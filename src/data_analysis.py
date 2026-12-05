
"""
data_analysis.py

Analyzes dataset quality, class imbalance,
duplicate records, conflicting labels and text lengths.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "legal_text_classification.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "data_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_dataset():

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "case_id",
        "case_outcome",
        "case_title",
        "case_text"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("=" * 60)
    print("LEGAL AI - DATASET ANALYSIS")
    print("=" * 60)

    # 2. Dataset overview
    print("\n1. DATASET OVERVIEW")
    print("Total records:", len(df))
    print("Total columns:", len(df.columns))
    print("Column names:", df.columns.tolist())

    # 3. Missing values
    print("\n2. MISSING VALUES")
    print(df.isnull().sum())

    # 4. Duplicate records
    print("\n3. DUPLICATE ANALYSIS")
    print("Complete duplicate rows:", df.duplicated().sum())
    print("Repeated case IDs:", df["case_id"].duplicated().sum())

    # Create temporary analysis copy
    valid_df = df.dropna(
        subset=["case_text", "case_outcome"]
    ).copy()

    # Normalize whitespace and case for duplicate analysis
    valid_df["normalized_text"] = (
        valid_df["case_text"]
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    valid_df["normalized_label"] = (
        valid_df["case_outcome"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    empty_texts = valid_df["normalized_text"].eq("").sum()
    empty_labels = valid_df["normalized_label"].eq("").sum()

    print("Empty text records:", empty_texts)
    print("Empty labels:", empty_labels)

    valid_df = valid_df[
        valid_df["normalized_text"].ne("")
        & valid_df["normalized_label"].ne("")
    ].copy()

    print("Valid records for analysis:", len(valid_df))

    print(
        "Repeated normalized texts:",
        valid_df["normalized_text"].duplicated().sum()
    )

    # 5. Conflicting labels
    print("\n4. CONFLICTING LABEL ANALYSIS")

    label_counts = valid_df.groupby(
        "normalized_text"
    )["normalized_label"].nunique()

    conflicting_texts = label_counts[label_counts > 1]

    conflict_records = valid_df[
        valid_df["normalized_text"].isin(
            conflicting_texts.index
        )
    ]

    print(
        "Unique texts with multiple labels:",
        len(conflicting_texts)
    )

    print(
        "Total records involved in conflicts:",
        len(conflict_records)
    )

    conflict_records[
        ["case_id", "case_title", "case_outcome", "case_text"]
    ].to_csv(
        OUTPUT_DIR / "conflicting_labels.csv",
        index=False
    )

    # 6. Class distribution
    print("\n5. CLASS DISTRIBUTION")

    class_counts = valid_df["normalized_label"].value_counts()

    class_distribution = pd.DataFrame({
        "count": class_counts,
        "percentage": (
            class_counts / len(valid_df) * 100
        ).round(2)
    })

    print(class_distribution)

    class_distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv"
    )

    majority_baseline = class_counts.max() / len(valid_df)

    print(
        f"\nMajority-class baseline: "
        f"{majority_baseline:.2%}"
    )

    # 7. Text length analysis
    print("\n6. TEXT LENGTH ANALYSIS")

    valid_df["word_count"] = (
        valid_df["normalized_text"]
        .str.split()
        .str.len()
    )

    length_stats = valid_df["word_count"].describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )

    print(length_stats)

    length_stats.to_csv(
        OUTPUT_DIR / "text_length_statistics.csv"
    )

    print("\n7. TEXT LENGTH COVERAGE")

    for limit in [300, 500, 750, 1000, 1500, 2000]:

        coverage = (
            valid_df["word_count"] <= limit
        ).mean() * 100

        print(
            f"Documents within {limit} words: "
            f"{coverage:.2f}%"
        )

    # 8. Class distribution visualization
    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=class_counts.index,
        y=class_counts.values,
        color="steelblue"
    )

    plt.title("Legal Citation Treatment Class Distribution")
    plt.xlabel("Category")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=300
    )

    plt.close()

    # 9. Text length visualization
    plt.figure(figsize=(10, 6))

    sns.histplot(
        valid_df["word_count"],
        bins=60,
        color="teal",
        log_scale=True
    )

    plt.title("Legal Text Length Distribution")
    plt.xlabel("Number of Words (Log Scale)")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "text_length_distribution.png",
        dpi=300
    )

    plt.close()

    print("\n" + "=" * 60)
    print("DATASET ANALYSIS COMPLETED")
    print("Reports saved to:", OUTPUT_DIR)
    print("Original dataset remains unchanged.")
    print("=" * 60)


if __name__ == "__main__":
    analyze_dataset()
