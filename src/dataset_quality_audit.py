
"""
dataset_quality_audit.py

Advanced dataset quality investigation
for LegalAI-LSTM V2.

The reserved test dataset is not accessed.
"""

import json
import re
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import confusion_matrix

from config import (
    CLASS_NAMES,
    TEXT_COLUMN,
    LABEL_COLUMN,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    MODEL_DIR,
    OUTPUT_DIR,
    create_directories
)


# ==========================================
# CONFIGURATION
# ==========================================

AUDIT_DIR = OUTPUT_DIR / "dataset_quality"

BEST_MODEL_PATH = (
    MODEL_DIR
    / "optimized"
    / "best_optimized_model.joblib"
)

SIMILARITY_THRESHOLD = 0.90
BATCH_SIZE = 64


# ==========================================
# NORMALIZE TEXT
# ==========================================

def normalize_text(text):

    text = str(text).lower().strip()

    text = re.sub(r"\s+", " ", text)

    return text


# ==========================================
# LOAD DATASETS
# ==========================================

def load_datasets():

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    val_df = pd.read_csv(VAL_DATA_PATH)

    required_columns = [
        "case_id",
        "case_title",
        TEXT_COLUMN,
        LABEL_COLUMN
    ]

    for name, df in [
        ("Training", train_df),
        ("Validation", val_df)
    ]:

        for column in required_columns:

            if column not in df.columns:
                raise ValueError(
                    f"{name}: missing {column}"
                )

        if df[TEXT_COLUMN].isna().any():
            raise ValueError(
                f"{name}: missing document text"
            )

        if set(df[LABEL_COLUMN]) != set(CLASS_NAMES):
            raise ValueError(
                f"{name}: unexpected labels"
            )

    print("\nDATASET INFORMATION")
    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Test dataset not accessed.")

    return train_df, val_df


# ==========================================
# CASE ID AND TITLE OVERLAP
# ==========================================

def audit_case_overlap(train_df, val_df):

    print("\n1. CASE OVERLAP ANALYSIS")

    results = {}

    for column in ["case_id", "case_title"]:

        train_values = (
            train_df[column]
            .dropna()
            .map(normalize_text)
        )

        val_values = (
            val_df[column]
            .dropna()
            .map(normalize_text)
        )

        train_values = train_values[train_values != ""]
        val_values = val_values[val_values != ""]

        train_set = set(train_values)
        val_set = set(val_values)

        overlap = train_set.intersection(val_set)

        affected_val = val_values.isin(overlap).sum()

        results[column] = {
            "unique_training_values": len(train_set),
            "unique_validation_values": len(val_set),
            "overlapping_unique_values": len(overlap),
            "affected_validation_records": int(affected_val),
            "affected_validation_percentage": round(
                100 * affected_val / len(val_df),
                4
            )
        }

        pd.DataFrame({
            column: sorted(overlap)
        }).to_csv(
            AUDIT_DIR / f"{column}_overlap.csv",
            index=False
        )

        print(f"\nColumn: {column}")
        print("Overlapping unique values:", len(overlap))
        print("Affected validation records:", affected_val)

        print(
            "Affected percentage:",
            f"{100 * affected_val / len(val_df):.2f}%"
        )

    return results


# ==========================================
# NEAR-DUPLICATE DETECTION
# ==========================================

def audit_near_duplicates(train_df, val_df):

    print("\n2. NEAR-DUPLICATE ANALYSIS")

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32
    )

    train_features = vectorizer.fit_transform(
        train_df[TEXT_COLUMN].astype(str)
    )

    val_features = vectorizer.transform(
        val_df[TEXT_COLUMN].astype(str)
    )

    print("Training features:", train_features.shape)
    print("Validation features:", val_features.shape)

    records = []

    total = len(val_df)

    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        similarities = cosine_similarity(
            val_features[start:end],
            train_features
        )

        best_indices = np.argmax(
            similarities,
            axis=1
        )

        best_scores = np.max(
            similarities,
            axis=1
        )

        for offset, (train_index, score) in enumerate(
            zip(best_indices, best_scores)
        ):

            val_index = start + offset

            train_row = train_df.iloc[train_index]
            val_row = val_df.iloc[val_index]

            records.append({
                "validation_index": val_index,
                "training_index": int(train_index),
                "similarity": float(score),
                "training_case_id": train_row["case_id"],
                "validation_case_id": val_row["case_id"],
                "training_label": train_row[LABEL_COLUMN],
                "validation_label": val_row[LABEL_COLUMN],
                "same_label": (
                    train_row[LABEL_COLUMN]
                    == val_row[LABEL_COLUMN]
                )
            })

        if end % 512 == 0 or end == total:

            print(
                f"Processed {end}/{total} "
                "validation documents"
            )

    similarity_df = pd.DataFrame(records)

    similarity_df.to_csv(
        AUDIT_DIR / "nearest_training_documents.csv",
        index=False
    )

    near_duplicates = similarity_df[
        similarity_df["similarity"]
        >= SIMILARITY_THRESHOLD
    ].copy()

    conflicting = near_duplicates[
        ~near_duplicates["same_label"]
    ]

    near_duplicates.to_csv(
        AUDIT_DIR / "near_duplicates.csv",
        index=False
    )

    conflicting.to_csv(
        AUDIT_DIR / "conflicting_near_duplicates.csv",
        index=False
    )

    results = {
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "mean_nearest_similarity": float(
            similarity_df["similarity"].mean()
        ),
        "median_nearest_similarity": float(
            similarity_df["similarity"].median()
        ),
        "near_duplicate_count": len(near_duplicates),
        "conflicting_near_duplicate_count": len(conflicting),
        "near_duplicate_percentage": round(
            100 * len(near_duplicates) / total,
            4
        )
    }

    print("\nSIMILARITY DISTRIBUTION")

    for threshold in [0.70, 0.80, 0.90, 0.95, 0.99]:

        count = int(
            (similarity_df["similarity"] >= threshold).sum()
        )

        results[f"similarity_at_least_{threshold}"] = count

        print(
            f"Similarity >= {threshold:.2f}: "
            f"{count} documents"
        )

    print("\nPotential near duplicates:", len(near_duplicates))
    print("Conflicting labels:", len(conflicting))

    return results


# ==========================================
# PREDICTION ERROR ANALYSIS
# ==========================================

def audit_prediction_errors(val_df):

    print("\n3. PREDICTION ERROR ANALYSIS")

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {BEST_MODEL_PATH}"
        )

    # Load only our locally generated model.
    model = joblib.load(BEST_MODEL_PATH)

    texts = val_df[TEXT_COLUMN].astype(str).tolist()

    predictions = model.predict(texts)

    scores = model.decision_function(texts)

    sorted_scores = np.sort(scores, axis=1)

    score_margins = (
        sorted_scores[:, -1]
        - sorted_scores[:, -2]
    )

    analysis_df = val_df.copy()

    analysis_df["predicted_label"] = predictions

    analysis_df["correct"] = (
        analysis_df[LABEL_COLUMN]
        == analysis_df["predicted_label"]
    )

    analysis_df["decision_margin"] = score_margins

    analysis_df["text_excerpt"] = (
        analysis_df[TEXT_COLUMN]
        .astype(str)
        .str.slice(0, 1000)
    )

    errors = analysis_df[
        ~analysis_df["correct"]
    ].copy()

    errors = errors.sort_values(
        "decision_margin",
        ascending=False
    )

    export_columns = [
        "case_id",
        "case_title",
        LABEL_COLUMN,
        "predicted_label",
        "decision_margin",
        "text_excerpt"
    ]

    errors[export_columns].to_csv(
        AUDIT_DIR / "misclassified_documents.csv",
        index=False
    )

    errors[export_columns].head(100).to_csv(
        AUDIT_DIR / "high_margin_errors.csv",
        index=False
    )

    confusion = confusion_matrix(
        val_df[LABEL_COLUMN],
        predictions,
        labels=CLASS_NAMES
    )

    pairs = []

    for i, actual in enumerate(CLASS_NAMES):

        for j, predicted in enumerate(CLASS_NAMES):

            if i != j and confusion[i, j] > 0:

                pairs.append({
                    "actual_label": actual,
                    "predicted_label": predicted,
                    "count": int(confusion[i, j])
                })

    confusion_df = pd.DataFrame(
        pairs,
        columns=[
            "actual_label",
            "predicted_label",
            "count"
        ]
    ).sort_values(
        "count",
        ascending=False
    )

    confusion_df.to_csv(
        AUDIT_DIR / "confused_label_pairs.csv",
        index=False
    )

    print("Correct predictions:", int(analysis_df["correct"].sum()))
    print("Incorrect predictions:", len(errors))

    print("\nTOP 10 CONFUSED LABEL PAIRS")

    print(
        confusion_df.head(10).to_string(index=False)
    )

    return {
        "correct_predictions": int(
            analysis_df["correct"].sum()
        ),
        "incorrect_predictions": len(errors),
        "error_rate": float(
            len(errors) / len(val_df)
        ),
        "top_confused_pairs": (
            confusion_df.head(10).to_dict("records")
        )
    }


# ==========================================
# LEGAL LABEL CONTEXT ANALYSIS
# ==========================================

def audit_label_context(train_df):

    print("\n4. LEGAL LABEL CONTEXT ANALYSIS")

    records = []

    patterns = {
        label: re.compile(
            r"\b" + r"\s+".join(
                re.escape(word)
                for word in label.split()
            ) + r"\b",
            flags=re.IGNORECASE
        )
        for label in CLASS_NAMES
    }

    for _, row in train_df.iterrows():

        text = str(row[TEXT_COLUMN])

        actual_label = row[LABEL_COLUMN]

        detected_labels = [
            label
            for label, pattern in patterns.items()
            if pattern.search(text)
        ]

        records.append({
            "case_id": row["case_id"],
            "actual_label": actual_label,
            "actual_label_present": (
                actual_label in detected_labels
            ),
            "detected_label_count": len(detected_labels),
            "detected_labels": ", ".join(detected_labels)
        })

    context_df = pd.DataFrame(records)

    context_df.to_csv(
        AUDIT_DIR / "label_context_analysis.csv",
        index=False
    )

    summary_df = context_df.groupby(
        "actual_label"
    ).agg(
        documents=("case_id", "size"),
        actual_label_present=("actual_label_present", "sum"),
        average_detected_labels=("detected_label_count", "mean")
    )

    summary_df["label_presence_percentage"] = (
        100
        * summary_df["actual_label_present"]
        / summary_df["documents"]
    )

    summary_df.to_csv(
        AUDIT_DIR / "label_context_summary.csv"
    )

    multiple_labels = int(
        (context_df["detected_label_count"] > 1).sum()
    )

    actual_label_missing = int(
        (~context_df["actual_label_present"]).sum()
    )

    print("\nLABEL CONTEXT SUMMARY")

    print(summary_df.round(4).to_string())

    print(
        "\nDocuments containing multiple label terms:",
        multiple_labels
    )

    print(
        "Documents without their literal label term:",
        actual_label_missing
    )

    return {
        "documents_with_multiple_label_terms": multiple_labels,
        "documents_without_literal_label": actual_label_missing,
        "multiple_label_percentage": round(
            100 * multiple_labels / len(train_df),
            4
        ),
        "missing_literal_label_percentage": round(
            100 * actual_label_missing / len(train_df),
            4
        )
    }


# ==========================================
# MAIN AUDIT PIPELINE
# ==========================================

def run_audit():

    start_time = time.perf_counter()

    create_directories()

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("LEGAL AI - DATASET QUALITY AUDIT")
    print("=" * 65)

    train_df, val_df = load_datasets()

    overlap_results = audit_case_overlap(
        train_df,
        val_df
    )

    duplicate_results = audit_near_duplicates(
        train_df,
        val_df
    )

    error_results = audit_prediction_errors(
        val_df
    )

    context_results = audit_label_context(
        train_df
    )

    total_time = time.perf_counter() - start_time

    report = {
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "test_dataset_used": False,
        "case_overlap": overlap_results,
        "near_duplicates": duplicate_results,
        "prediction_errors": error_results,
        "label_context": context_results,
        "audit_time_seconds": round(total_time, 2)
    }

    (
        AUDIT_DIR / "dataset_quality_report.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL DATASET QUALITY SUMMARY")
    print("=" * 65)

    print(
        "Overlapping case IDs:",
        overlap_results["case_id"]["overlapping_unique_values"]
    )

    print(
        "Overlapping case titles:",
        overlap_results["case_title"]["overlapping_unique_values"]
    )

    print(
        "Potential near duplicates:",
        duplicate_results["near_duplicate_count"]
    )

    print(
        "Conflicting near duplicates:",
        duplicate_results["conflicting_near_duplicate_count"]
    )

    print(
        "Incorrect predictions:",
        error_results["incorrect_predictions"]
    )

    print(
        "Documents with multiple label terms:",
        context_results["documents_with_multiple_label_terms"]
    )

    print(
        "Documents without literal label:",
        context_results["documents_without_literal_label"]
    )

    print(
        f"Total audit time: {total_time / 60:.2f} minutes"
    )

    print("\nReports saved to:", AUDIT_DIR)

    print("\n" + "=" * 65)
    print("DATASET QUALITY AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    run_audit()
