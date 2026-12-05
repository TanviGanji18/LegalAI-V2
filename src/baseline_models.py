
"""
baseline_models.py

Trains traditional machine learning baselines
for LegalAI-LSTM V2.

Models:
1. Dummy Classifier
2. TF-IDF + Logistic Regression
3. TF-IDF + Linear SVM

Models are evaluated on validation data only.
The test dataset remains reserved.
"""

import json
import time
import numpy as np

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from config import (
    RANDOM_STATE,
    TEXT_COLUMN,
    LABEL_COLUMN,
    CLASS_NAMES,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    MODEL_DIR,
    OUTPUT_DIR,
    create_directories
)


# ==========================================
# OUTPUT DIRECTORIES
# ==========================================

BASELINE_MODEL_DIR = MODEL_DIR / "baselines"

BASELINE_OUTPUT_DIR = OUTPUT_DIR / "baselines"


# ==========================================
# LOAD DATASETS
# ==========================================

def load_datasets():

    train_df = pd.read_csv(TRAIN_DATA_PATH)

    val_df = pd.read_csv(VAL_DATA_PATH)

    for name, df in [

        ("Training", train_df),
        ("Validation", val_df)

    ]:

        if df[
            [TEXT_COLUMN, LABEL_COLUMN]
        ].isnull().any().any():

            raise ValueError(
                f"{name} data contains missing values."
            )

        if set(df[LABEL_COLUMN]) != set(CLASS_NAMES):

            raise ValueError(
                f"{name} data has unexpected labels."
            )

    X_train = train_df[TEXT_COLUMN].tolist()

    y_train = train_df[LABEL_COLUMN].tolist()

    X_val = val_df[TEXT_COLUMN].tolist()

    y_val = val_df[LABEL_COLUMN].tolist()

    return X_train, X_val, y_train, y_val


# ==========================================
# TF-IDF FEATURE EXTRACTION
# ==========================================

def create_vectorizer():

    return TfidfVectorizer(

        max_features=50000,

        ngram_range=(1, 2),

        min_df=2,

        max_df=0.98,

        sublinear_tf=True,

        lowercase=True,

        strip_accents=None,

        token_pattern=r"(?u)\b\w+\b",

        dtype=np.float32

    )


# ==========================================
# CREATE BASELINE MODELS
# ==========================================

def create_models():

    models = {

        "dummy_classifier": DummyClassifier(

            strategy="most_frequent",

            random_state=RANDOM_STATE

        ),

        "logistic_regression": Pipeline([

            (
                "tfidf",
                create_vectorizer()
            ),

            (
                "classifier",

                LogisticRegression(

                    C=1.0,

                    max_iter=1000,

                    class_weight="balanced",

                    solver="lbfgs",

                    random_state=RANDOM_STATE

                )
            )

        ]),

        "linear_svm": Pipeline([

            (
                "tfidf",
                create_vectorizer()
            ),

            (
                "classifier",

                LinearSVC(

                    C=1.0,

                    class_weight="balanced",

                    max_iter=5000,

                    random_state=RANDOM_STATE

                )
            )

        ])

    }

    return models


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(
    model_name,
    y_true,
    y_pred
):

    metrics = {

        "model": model_name,

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="weighted",
                zero_division=0
            )
        )

    }

    print("\nPERFORMANCE METRICS")

    for key, value in metrics.items():

        if key != "model":

            print(f"{key}: {value:.4f}")

    # Classification report
    report = classification_report(

        y_true,

        y_pred,

        labels=CLASS_NAMES,

        zero_division=0

    )

    print("\nCLASSIFICATION REPORT")

    print(report)

    report_path = (

        BASELINE_OUTPUT_DIR
        / f"{model_name}_report.txt"

    )

    report_path.write_text(

        report,

        encoding="utf-8"

    )

    # Machine-readable classification report
    report_dict = classification_report(

        y_true,

        y_pred,

        labels=CLASS_NAMES,

        output_dict=True,

        zero_division=0

    )

    json_report_path = (

        BASELINE_OUTPUT_DIR
        / f"{model_name}_report.json"

    )

    json_report_path.write_text(

        json.dumps(report_dict, indent=4),

        encoding="utf-8"

    )

    return metrics


# ==========================================
# CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
    model_name,
    y_true,
    y_pred
):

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

        BASELINE_OUTPUT_DIR
        / f"{model_name}_confusion_matrix.csv"

    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(

        matrix_df,

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    plt.title(
        f"Confusion Matrix - {model_name}"
    )

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.xticks(rotation=45, ha="right")

    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(

        BASELINE_OUTPUT_DIR
        / f"{model_name}_confusion_matrix.png",

        dpi=200

    )

    plt.close()


# ==========================================
# MODEL COMPARISON VISUALIZATION
# ==========================================

def save_comparison_chart(results_df):

    metrics = [

        "accuracy",

        "balanced_accuracy",

        "macro_f1",

        "weighted_f1"

    ]

    plot_df = results_df.melt(

        id_vars="model",

        value_vars=metrics,

        var_name="metric",

        value_name="score"

    )

    plt.figure(figsize=(13, 7))

    sns.barplot(

        data=plot_df,

        x="model",

        y="score",

        hue="metric"

    )

    plt.title(
        "Baseline Model Performance Comparison"
    )

    plt.xlabel("Model")

    plt.ylabel("Validation Score")

    plt.ylim(0, 1)

    plt.tight_layout()

    plt.savefig(

        BASELINE_OUTPUT_DIR
        / "baseline_comparison.png",

        dpi=200

    )

    plt.close()


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def train_baseline_models():

    create_directories()

    BASELINE_MODEL_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    BASELINE_OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    print("=" * 60)

    print("LEGAL AI - BASELINE MODEL TRAINING")

    print("=" * 60)

    # 1. Load data
    X_train, X_val, y_train, y_val = (
        load_datasets()
    )

    print("\n1. DATASET LOADING")

    print("Training documents:", len(X_train))

    print("Validation documents:", len(X_val))

    print(
        "Test dataset reserved for final evaluation."
    )

    # 2. Create models
    models = create_models()

    results = []

    # 3. Train each model
    for model_name, model in models.items():

        print("\n" + "=" * 60)

        print(
            f"TRAINING: {model_name.upper()}"
        )

        print("=" * 60)

        start_time = time.perf_counter()

        # Dummy model does not need text features
        if model_name == "dummy_classifier":

            model.fit(

                [[0]] * len(y_train),

                y_train

            )

        else:

            model.fit(X_train, y_train)

        training_time = (
            time.perf_counter() - start_time
        )

        print(
            f"Training time: {training_time:.2f} seconds"
        )

        # 4. Validation predictions
        start_time = time.perf_counter()

        if model_name == "dummy_classifier":

            y_pred = model.predict(

                [[0]] * len(y_val)

            )

        else:

            y_pred = model.predict(X_val)

        prediction_time = (
            time.perf_counter() - start_time
        )

        # 5. Evaluate
        metrics = evaluate_model(

            model_name,

            y_val,

            y_pred

        )

        metrics["training_time_seconds"] = round(

            training_time,

            4

        )

        metrics["prediction_time_seconds"] = round(

            prediction_time,

            4

        )

        # 6. Save confusion matrix
        save_confusion_matrix(

            model_name,

            y_val,

            y_pred

        )

        # 7. Save model
        model_path = (

            BASELINE_MODEL_DIR
            / f"{model_name}.joblib"

        )

        joblib.dump(

            model,

            model_path,

            compress=3

        )

        model_size_mb = (

            model_path.stat().st_size
            / (1024 * 1024)

        )

        metrics["model_size_mb"] = round(

            model_size_mb,

            4

        )

        print("\nModel saved to:", model_path)

        print(
            f"Model size: {model_size_mb:.2f} MB"
        )

        results.append(metrics)

    # 8. Compare models
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(

        by=["macro_f1", "accuracy"],

        ascending=False

    ).reset_index(drop=True)

    print("\n" + "=" * 60)

    print("FINAL BASELINE MODEL COMPARISON")

    print("=" * 60)

    print(

        results_df[

            [

                "model",

                "accuracy",

                "balanced_accuracy",

                "macro_f1",

                "weighted_f1",

                "model_size_mb"

            ]

        ].round(4).to_string(index=False)

    )

    # 9. Save comparison results
    results_df.to_csv(

        BASELINE_OUTPUT_DIR
        / "baseline_results.csv",

        index=False

    )

    save_comparison_chart(results_df)

    # 10. Select best baseline
    best_model = results_df.iloc[0]

    summary = {

        "selection_metric": "macro_f1",

        "evaluation_dataset": "validation",

        "best_model": str(
            best_model["model"]
        ),

        "accuracy": float(
            best_model["accuracy"]
        ),

        "balanced_accuracy": float(
            best_model["balanced_accuracy"]
        ),

        "macro_f1": float(
            best_model["macro_f1"]
        ),

        "weighted_f1": float(
            best_model["weighted_f1"]
        ),

        "model_size_mb": float(
            best_model["model_size_mb"]
        ),

        "test_dataset_used": False

    }

    summary_path = (

        BASELINE_OUTPUT_DIR
        / "best_baseline.json"

    )

    summary_path.write_text(

        json.dumps(summary, indent=4),

        encoding="utf-8"

    )

    print("\nBEST BASELINE MODEL")

    print("Model:", summary["best_model"])

    print(
        f"Validation accuracy: "
        f"{summary['accuracy']:.2%}"
    )

    print(
        f"Validation Macro F1: "
        f"{summary['macro_f1']:.4f}"
    )

    print("\n" + "=" * 60)

    print("BASELINE MODEL TRAINING COMPLETED")

    print("=" * 60)

    print("\nModels saved to:", BASELINE_MODEL_DIR)

    print("Reports saved to:", BASELINE_OUTPUT_DIR)

    return results_df


if __name__ == "__main__":

    train_baseline_models()
