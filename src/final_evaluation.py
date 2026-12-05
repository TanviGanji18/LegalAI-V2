
"""
Final evaluation of the selected LegalAI V2 model.

The model is frozen before test evaluation.
No model training or hyperparameter tuning is performed.
"""

import json
import hashlib
import time
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import (
    CLASS_NAMES,
    TEXT_COLUMN,
    LABEL_COLUMN,
    GROUP_COLUMN,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    TEST_DATA_PATH,
    MODEL_DIR,
    OUTPUT_DIR
)


MODEL_PATH = (
    MODEL_DIR / "optimized"
    / "best_optimized_model.joblib"
)

REPORT_DIR = OUTPUT_DIR / "final_evaluation"

MODEL_METRICS_PATH = (
    OUTPUT_DIR / "optimization"
    / "best_model_metrics.json"
)


def normalize_title(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+", " ", str(value).lower().strip()
    )


def calculate_metrics(y_true, y_pred):

    if len(y_true) == 0:
        return None

    return {
        "samples": len(y_true),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred,
                labels=CLASS_NAMES,
                average="weighted",
                zero_division=0
            )
        )
    }


def validate_dataset(df, name):

    required_columns = [
        "case_id",
        "case_title",
        TEXT_COLUMN,
        LABEL_COLUMN,
        GROUP_COLUMN
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{name}: missing column {column}"
            )

    for column in [
        TEXT_COLUMN, LABEL_COLUMN, GROUP_COLUMN
    ]:
        if df[column].isna().any():
            raise ValueError(
                f"{name}: missing values in {column}"
            )

    if set(df[LABEL_COLUMN]) != set(CLASS_NAMES):
        raise ValueError(
            f"{name}: unexpected class distribution"
        )


def save_confusion_matrix(y_true, y_pred):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_NAMES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.to_csv(
        REPORT_DIR / "test_confusion_matrix.csv"
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        matrix_df,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Final Test Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "test_confusion_matrix.png",
        dpi=200
    )

    plt.close()


def run_final_evaluation():

    start_time = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("LEGAL AI - FINAL MODEL EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not MODEL_METRICS_PATH.exists():
        raise FileNotFoundError(MODEL_METRICS_PATH)

    validation_metrics = json.loads(
        MODEL_METRICS_PATH.read_text(
            encoding="utf-8"
        )
    )

    # Record the frozen model identity.

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    # Load only our trusted, locally generated model.

    model = joblib.load(MODEL_PATH)

    print("\nSelected model: Optimized Linear SVM")
    print("Model SHA256:", model_hash)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    val_df = pd.read_csv(VAL_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    for name, df in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        validate_dataset(df, name)

    print("\nDATASET INFORMATION")
    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Test samples:", len(test_df))

    # Check exact text-group leakage.

    train_groups = set(train_df[GROUP_COLUMN])
    val_groups = set(val_df[GROUP_COLUMN])
    test_groups = set(test_df[GROUP_COLUMN])

    train_test_overlap = (
        train_groups & test_groups
    )

    val_test_overlap = (
        val_groups & test_groups
    )

    print("\nDATA LEAKAGE CHECK")
    print(
        "Train-test text overlap:",
        len(train_test_overlap)
    )
    print(
        "Validation-test text overlap:",
        len(val_test_overlap)
    )

    if train_test_overlap or val_test_overlap:
        raise RuntimeError(
            "Exact text leakage detected. "
            "Evaluation stopped."
        )

    # Check case title and case ID overlap.

    development_df = pd.concat(
        [train_df, val_df],
        ignore_index=True
    )

    development_titles = set(
        development_df["case_title"]
        .map(normalize_title)
    )

    development_titles.discard("")

    test_titles = (
        test_df["case_title"]
        .map(normalize_title)
    )

    shared_title_mask = test_titles.isin(
        development_titles
    )

    development_ids = set(
        development_df["case_id"]
        .dropna()
        .astype(str)
    )

    shared_id_mask = (
        test_df["case_id"]
        .notna()
        & test_df["case_id"]
        .astype(str)
        .isin(development_ids)
    )

    unseen_title_mask = (
        ~shared_title_mask
        & test_titles.ne("")
    )

    print(
        "Test records with shared titles:",
        int(shared_title_mask.sum())
    )

    print(
        "Test records with shared case IDs:",
        int(shared_id_mask.sum())
    )

    # Final test predictions.

    X_test = (
        test_df[TEXT_COLUMN]
        .astype(str)
        .tolist()
    )

    y_test = (
        test_df[LABEL_COLUMN]
        .astype(str)
        .to_numpy()
    )

    prediction_start = time.perf_counter()

    predictions = model.predict(X_test)

    prediction_time = (
        time.perf_counter() - prediction_start
    )

    metrics = calculate_metrics(
        y_test, predictions
    )

    # Evaluate subsets separately.

    shared_title_metrics = calculate_metrics(
        y_test[shared_title_mask.to_numpy()],
        predictions[shared_title_mask.to_numpy()]
    )

    unseen_title_metrics = calculate_metrics(
        y_test[unseen_title_mask.to_numpy()],
        predictions[unseen_title_mask.to_numpy()]
    )

    # Save classification report.

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_NAMES,
        zero_division=0
    )

    print("\nFINAL TEST CLASSIFICATION REPORT\n")
    print(report)

    (
        REPORT_DIR / "classification_report.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    (
        REPORT_DIR / "classification_report.json"
    ).write_text(
        json.dumps(report_dict, indent=4),
        encoding="utf-8"
    )

    save_confusion_matrix(
        y_test, predictions
    )

    # Save individual predictions.

    predictions_df = test_df[[
        "case_id",
        "case_title",
        LABEL_COLUMN
    ]].copy()

    predictions_df["predicted_label"] = predictions

    predictions_df["correct"] = (
        y_test == predictions
    )

    predictions_df["shared_case_title"] = (
        shared_title_mask.to_numpy()
    )

    predictions_df["shared_case_id"] = (
        shared_id_mask.to_numpy()
    )

    predictions_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    # Majority-class baseline.

    majority_label = (
        train_df[LABEL_COLUMN]
        .value_counts()
        .idxmax()
    )

    baseline_predictions = np.full(
        len(y_test),
        majority_label
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    # Final evaluation report.

    final_report = {
        "model": "optimized_linear_svm",
        "model_sha256": model_hash,
        "model_size_mb": round(
            MODEL_PATH.stat().st_size / (1024 ** 2),
            4
        ),
        "selection_metric": "validation_macro_f1",
        "model_configuration": {
            "features": validation_metrics["features"],
            "C": validation_metrics["C"],
            "class_weight": validation_metrics["class_weight"]
        },
        "validation_metrics": validation_metrics,
        "test_metrics": metrics,
        "majority_baseline": baseline_metrics,
        "test_shared_title_metrics": shared_title_metrics,
        "test_unseen_title_metrics": unseen_title_metrics,
        "data_quality": {
            "train_test_exact_text_overlap": len(
                train_test_overlap
            ),
            "validation_test_exact_text_overlap": len(
                val_test_overlap
            ),
            "shared_case_title_records": int(
                shared_title_mask.sum()
            ),
            "shared_case_id_records": int(
                shared_id_mask.sum()
            ),
            "missing_case_title_records": int(
                test_titles.eq("").sum()
            )
        },
        "prediction_time_seconds": round(
            prediction_time, 4
        ),
        "average_prediction_ms": round(
            prediction_time * 1000 / len(y_test),
            4
        ),
        "model_retrained": False,
        "intended_use": (
            "Experimental legal citation "
            "relationship classification"
        ),
        "limitations": [
            "Not a legal verdict prediction system.",
            "Not a substitute for legal advice.",
            "Class imbalance and label ambiguity.",
            "Potential case-level and near-duplicate leakage.",
            "Title-based subsets do not establish "
            "complete case independence."
        ]
    }

    (
        REPORT_DIR / "final_metrics.json"
    ).write_text(
        json.dumps(final_report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL PERFORMANCE")
    print("=" * 65)

    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")

    print(
        "Correct predictions:",
        int(np.sum(y_test == predictions))
    )

    print(
        "Incorrect predictions:",
        int(np.sum(y_test != predictions))
    )

    print("\nMAJORITY BASELINE")
    print(
        f"Accuracy: "
        f"{baseline_metrics['accuracy']:.2%}"
    )
    print(
        f"Macro F1: "
        f"{baseline_metrics['macro_f1']:.4f}"
    )

    print("\nSHARED CASE TITLE SUBSET")
    print(
        json.dumps(
            shared_title_metrics,
            indent=4
        )
    )

    print("\nUNSEEN CASE TITLE SUBSET")
    print(
        json.dumps(
            unseen_title_metrics,
            indent=4
        )
    )

    print(
        f"\nPrediction time: "
        f"{prediction_time:.2f} seconds"
    )

    print(
        f"Total evaluation time: "
        f"{time.perf_counter() - start_time:.2f} seconds"
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\n" + "=" * 65)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    run_final_evaluation()
