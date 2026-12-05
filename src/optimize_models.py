
"""
optimize_models.py

Advanced TF-IDF and Linear SVM optimization
for LegalAI-LSTM V2.

Features:
- Word-level TF-IDF
- Character-level TF-IDF
- Combined feature representation
- SVM hyperparameter optimization
- Class-weight optimization
- Validation-based model selection
- Performance comparison
- Model serialization and reload verification

The reserved test dataset is not used.
"""

import argparse
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.pipeline import (
    Pipeline,
    FeatureUnion
)

from sklearn.svm import LinearSVC

from sklearn.utils.class_weight import (
    compute_class_weight
)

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
    RANDOM_STATE,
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

OPTIMIZED_MODEL_DIR = (
    MODEL_DIR / "optimized"
)

OPTIMIZATION_OUTPUT_DIR = (
    OUTPUT_DIR / "optimization"
)

BEST_MODEL_PATH = (
    OPTIMIZED_MODEL_DIR
    / "best_optimized_model.joblib"
)

BASELINE_MACRO_F1 = 0.3912

BASELINE_ACCURACY = 0.4826

C_VALUES = [
    0.1,
    0.5,
    1.0,
    2.0,
    5.0
]

CLASS_WEIGHT_MODES = [
    "none",
    "balanced",
    "moderate"
]


# ==========================================
# CREATE DIRECTORIES
# ==========================================

def setup_directories():

    create_directories()

    OPTIMIZED_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OPTIMIZATION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# LOAD DATASETS
# ==========================================

def load_datasets():

    train_df = pd.read_csv(
        TRAIN_DATA_PATH
    )

    val_df = pd.read_csv(
        VAL_DATA_PATH
    )

    required_columns = [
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

            if df[column].isna().any():

                raise ValueError(
                    f"{name}: missing values "
                    f"in {column}"
                )

        if set(df[LABEL_COLUMN]) != set(
            CLASS_NAMES
        ):

            raise ValueError(
                f"{name}: unexpected labels"
            )

    X_train = (
        train_df[TEXT_COLUMN]
        .astype(str)
        .tolist()
    )

    X_val = (
        val_df[TEXT_COLUMN]
        .astype(str)
        .tolist()
    )

    y_train = (
        train_df[LABEL_COLUMN]
        .astype(str)
        .to_numpy()
    )

    y_val = (
        val_df[LABEL_COLUMN]
        .astype(str)
        .to_numpy()
    )

    print("\nDATASET INFORMATION")

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Validation samples:",
        len(X_val)
    )

    print(
        "Number of classes:",
        len(CLASS_NAMES)
    )

    print(
        "Test dataset reserved "
        "for final evaluation."
    )

    return (
        X_train,
        X_val,
        y_train,
        y_val
    )


# ==========================================
# WORD TF-IDF
# ==========================================

def create_word_vectorizer(
    ngram_range=(1, 2)
):

    return TfidfVectorizer(

        analyzer="word",

        ngram_range=ngram_range,

        max_features=50000,

        min_df=2,

        max_df=0.98,

        sublinear_tf=True,

        lowercase=True,

        token_pattern=r"(?u)\b\w+\b",

        dtype=np.float32

    )


# ==========================================
# CHARACTER TF-IDF
# ==========================================

def create_character_vectorizer():

    return TfidfVectorizer(

        analyzer="char_wb",

        ngram_range=(3, 5),

        max_features=50000,

        min_df=3,

        max_df=0.98,

        sublinear_tf=True,

        lowercase=True,

        dtype=np.float32

    )


# ==========================================
# COMBINED TF-IDF
# ==========================================

def create_combined_vectorizer():

    return FeatureUnion([

        (
            "word",
            create_word_vectorizer(
                (1, 2)
            )
        ),

        (
            "character",
            create_character_vectorizer()
        )

    ])


# ==========================================
# FEATURE REPRESENTATIONS
# ==========================================

def create_feature_configurations():

    return {

        "word_unigram_bigram":
            create_word_vectorizer(
                (1, 2)
            ),

        "word_unigram_trigram":
            create_word_vectorizer(
                (1, 3)
            ),

        "character_ngram":
            create_character_vectorizer(),

        "combined_word_character":
            create_combined_vectorizer()

    }


# ==========================================
# CLASS WEIGHTS
# ==========================================

def create_class_weights(y_train):

    classes = np.array(CLASS_NAMES)

    balanced_weights = compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y_train

    )

    # Moderate weighting:
    # Square root of balanced weights.

    moderate_weights = np.sqrt(
        balanced_weights
    )

    # Normalize average per-sample weight
    # to approximately 1.

    counts = np.array([

        np.sum(y_train == label)

        for label in classes

    ])

    normalization = np.average(

        moderate_weights,

        weights=counts

    )

    moderate_weights = (
        moderate_weights
        / normalization
    )

    moderate_mapping = {

        str(label): float(weight)

        for label, weight in zip(

            classes,

            moderate_weights

        )

    }

    print("\nMODERATE CLASS WEIGHTS")

    for label, weight in (
        moderate_mapping.items()
    ):

        print(
            f"{label}: {weight:.4f}"
        )

    return {

        "none": None,

        "balanced": "balanced",

        "moderate": moderate_mapping

    }


# ==========================================
# CREATE SVM CLASSIFIER
# ==========================================

def create_classifier(
    C,
    class_weight
):

    return LinearSVC(

        C=C,

        class_weight=class_weight,

        max_iter=10000,

        random_state=RANDOM_STATE

    )


# ==========================================
# EVALUATE PREDICTIONS
# ==========================================

def calculate_metrics(
    y_true,
    y_pred
):

    return {

        "accuracy": float(

            accuracy_score(
                y_true,
                y_pred
            )

        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(
                y_true,
                y_pred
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


# ==========================================
# SAVE CLASSIFICATION REPORT
# ==========================================

def save_classification_report(
    y_true,
    y_pred
):

    report = classification_report(

        y_true,

        y_pred,

        labels=CLASS_NAMES,

        zero_division=0

    )

    print("\nCLASSIFICATION REPORT\n")

    print(report)

    (
        OPTIMIZATION_OUTPUT_DIR
        / "classification_report.txt"
    ).write_text(

        report,

        encoding="utf-8"

    )

    report_dict = classification_report(

        y_true,

        y_pred,

        labels=CLASS_NAMES,

        output_dict=True,

        zero_division=0

    )

    (
        OPTIMIZATION_OUTPUT_DIR
        / "classification_report.json"
    ).write_text(

        json.dumps(
            report_dict,
            indent=4
        ),

        encoding="utf-8"

    )


# ==========================================
# SAVE CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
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

        OPTIMIZATION_OUTPUT_DIR
        / "confusion_matrix.csv"

    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(

        matrix_df,

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    plt.title(
        "Optimized SVM - "
        "Validation Confusion Matrix"
    )

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(

        OPTIMIZATION_OUTPUT_DIR
        / "confusion_matrix.png",

        dpi=200

    )

    plt.close()


# ==========================================
# SAVE COMPARISON CHART
# ==========================================

def save_comparison_chart(results_df):

    top_results = (
        results_df
        .head(10)
        .copy()
    )

    top_results["experiment"] = (

        top_results["features"]

        + " | C="

        + top_results["C"].astype(str)

        + " | "

        + top_results["class_weight"]

    )

    top_results = (
        top_results.iloc[::-1]
    )

    plt.figure(figsize=(14, 8))

    plt.barh(

        top_results["experiment"],

        top_results["macro_f1"]

    )

    plt.axvline(

        BASELINE_MACRO_F1,

        linestyle="--",

        label="Original Linear SVM"

    )

    plt.xlabel("Validation Macro F1")

    plt.title(
        "Top 10 Optimization Experiments"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OPTIMIZATION_OUTPUT_DIR
        / "optimization_comparison.png",

        dpi=200

    )

    plt.close()


# ==========================================
# MAIN OPTIMIZATION PIPELINE
# ==========================================

def optimize_models(quick=False):

    setup_directories()

    start_time = time.perf_counter()

    print("=" * 65)

    print(
        "LEGAL AI - ADVANCED "
        "MODEL OPTIMIZATION"
    )

    print("=" * 65)

    (
        X_train,
        X_val,
        y_train,
        y_val

    ) = load_datasets()

    feature_configs = (
        create_feature_configurations()
    )

    class_weights = (
        create_class_weights(y_train)
    )

    if quick:

        c_values = [1.0]

        weight_modes = [
            "balanced",
            "moderate"
        ]

    else:

        c_values = C_VALUES

        weight_modes = CLASS_WEIGHT_MODES

    total_experiments = (

        len(feature_configs)

        * len(c_values)

        * len(weight_modes)

    )

    print(
        "\nTotal experiments:",
        total_experiments
    )

    results = []

    best_metrics = None

    best_pipeline = None

    experiment_number = 0

    # ======================================
    # FEATURE REPRESENTATION LOOP
    # ======================================

    for feature_name, vectorizer in (
        feature_configs.items()
    ):

        print("\n" + "=" * 65)

        print(
            "FEATURE REPRESENTATION:",
            feature_name
        )

        print("=" * 65)

        feature_start = (
            time.perf_counter()
        )

        # Fit ONLY on training documents.

        X_train_features = (
            vectorizer.fit_transform(
                X_train
            )
        )

        # Validation data is transformed
        # using the fitted vectorizer.

        X_val_features = (
            vectorizer.transform(
                X_val
            )
        )

        feature_time = (

            time.perf_counter()

            - feature_start

        )

        print(
            "Training feature shape:",
            X_train_features.shape
        )

        print(
            "Validation feature shape:",
            X_val_features.shape
        )

        print(
            "Feature extraction time:",
            f"{feature_time:.2f} seconds"
        )

        # ==================================
        # HYPERPARAMETER LOOP
        # ==================================

        for C in c_values:

            for weight_mode in weight_modes:

                experiment_number += 1

                print("\n" + "-" * 65)

                print(

                    f"EXPERIMENT "
                    f"{experiment_number}/"
                    f"{total_experiments}"

                )

                print(
                    "Features:",
                    feature_name
                )

                print("C:", C)

                print(
                    "Class weight:",
                    weight_mode
                )

                classifier = (
                    create_classifier(

                        C,

                        class_weights[
                            weight_mode
                        ]

                    )
                )

                train_start = (
                    time.perf_counter()
                )

                classifier.fit(

                    X_train_features,

                    y_train

                )

                training_time = (

                    time.perf_counter()

                    - train_start

                )

                predictions = (
                    classifier.predict(
                        X_val_features
                    )
                )

                metrics = calculate_metrics(

                    y_val,

                    predictions

                )

                metrics.update({

                    "experiment":
                        experiment_number,

                    "features":
                        feature_name,

                    "C":
                        float(C),

                    "class_weight":
                        weight_mode,

                    "feature_count":
                        int(
                            X_train_features
                            .shape[1]
                        ),

                    "feature_time_seconds":
                        round(
                            feature_time,
                            2
                        ),

                    "training_time_seconds":
                        round(
                            training_time,
                            2
                        )

                })

                results.append(metrics)

                print(

                    f"Accuracy: "
                    f"{metrics['accuracy']:.2%}"

                )

                print(

                    f"Macro F1: "
                    f"{metrics['macro_f1']:.4f}"

                )

                print(

                    f"Weighted F1: "
                    f"{metrics['weighted_f1']:.4f}"

                )

                print(

                    f"Training time: "
                    f"{training_time:.2f} sec"

                )

                # Select by Macro F1.
                # Accuracy is the tie-breaker.

                current_score = (

                    metrics["macro_f1"],

                    metrics["accuracy"]

                )

                if best_metrics is None:

                    improved = True

                else:

                    best_score = (

                        best_metrics[
                            "macro_f1"
                        ],

                        best_metrics[
                            "accuracy"
                        ]

                    )

                    improved = (
                        current_score
                        > best_score
                    )

                if improved:

                    best_metrics = (
                        metrics.copy()
                    )

                    best_pipeline = Pipeline([

                        (
                            "features",
                            vectorizer
                        ),

                        (
                            "classifier",
                            classifier
                        )

                    ])

                    print(
                        "NEW BEST MODEL FOUND"
                    )

                # Save progress after
                # every completed experiment.

                progress_df = pd.DataFrame(
                    results
                )

                progress_df.to_csv(

                    OPTIMIZATION_OUTPUT_DIR
                    / "experiment_progress.csv",

                    index=False

                )

        # Release sparse matrices before
        # processing the next representation.

        del X_train_features

        del X_val_features

        gc.collect()

    if best_pipeline is None:

        raise RuntimeError(
            "No valid model was selected."
        )

    # ======================================
    # SORT ALL RESULTS
    # ======================================

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(

        by=[
            "macro_f1",
            "accuracy"
        ],

        ascending=False

    ).reset_index(drop=True)

    results_df.insert(

        0,

        "rank",

        np.arange(
            1,
            len(results_df) + 1
        )

    )

    results_df.to_csv(

        OPTIMIZATION_OUTPUT_DIR
        / "optimization_results.csv",

        index=False

    )

    # ======================================
    # SAVE BEST MODEL
    # ======================================

    print("\nSAVING BEST OPTIMIZED MODEL")

    joblib.dump(

        best_pipeline,

        BEST_MODEL_PATH,

        compress=3

    )

    model_size_mb = (

        BEST_MODEL_PATH.stat().st_size

        / (1024 * 1024)

    )

    # ======================================
    # VERIFY MODEL RELOAD
    # ======================================

    # Load only the model generated locally
    # by this trusted training script.

    reloaded_model = joblib.load(
        BEST_MODEL_PATH
    )

    original_predictions = (
        best_pipeline.predict(X_val)
    )

    reloaded_predictions = (
        reloaded_model.predict(X_val)
    )

    np.testing.assert_array_equal(

        original_predictions,

        reloaded_predictions

    )

    print(
        "Saved model reload test passed."
    )

    # ======================================
    # SAVE FINAL REPORTS
    # ======================================

    save_classification_report(

        y_val,

        reloaded_predictions

    )

    save_confusion_matrix(

        y_val,

        reloaded_predictions

    )

    save_comparison_chart(
        results_df
    )

    total_time = (

        time.perf_counter()

        - start_time

    )

    best_metrics.update({

        "model": "optimized_linear_svm",

        "evaluation_dataset":
            "validation",

        "selection_metric":
            "macro_f1",

        "total_experiments":
            total_experiments,

        "quick_mode":
            quick,

        "model_size_mb":
            round(model_size_mb, 4),

        "total_time_seconds":
            round(total_time, 2),

        "baseline_macro_f1":
            BASELINE_MACRO_F1,

        "baseline_accuracy":
            BASELINE_ACCURACY,

        "macro_f1_improvement":

            float(

                best_metrics["macro_f1"]

                - BASELINE_MACRO_F1

            ),

        "test_dataset_used":
            False

    })

    (
        OPTIMIZATION_OUTPUT_DIR
        / "best_model_metrics.json"
    ).write_text(

        json.dumps(

            best_metrics,

            indent=4

        ),

        encoding="utf-8"

    )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 65)

    print("TOP 10 EXPERIMENTS")

    print("=" * 65)

    print(

        results_df[[

            "rank",

            "features",

            "C",

            "class_weight",

            "accuracy",

            "macro_f1",

            "weighted_f1"

        ]]

        .head(10)

        .to_string(index=False)

    )

    print("\n" + "=" * 65)

    print("BEST OPTIMIZED MODEL")

    print("=" * 65)

    print(

        "Features:",

        best_metrics["features"]

    )

    print(

        "C:",

        best_metrics["C"]

    )

    print(

        "Class weight:",

        best_metrics["class_weight"]

    )

    print(

        f"Accuracy: "
        f"{best_metrics['accuracy']:.2%}"

    )

    print(

        f"Balanced accuracy: "
        f"{best_metrics['balanced_accuracy']:.4f}"

    )

    print(

        f"Macro F1: "
        f"{best_metrics['macro_f1']:.4f}"

    )

    print(

        f"Weighted F1: "
        f"{best_metrics['weighted_f1']:.4f}"

    )

    print(

        f"Original SVM Macro F1: "
        f"{BASELINE_MACRO_F1:.4f}"

    )

    print(

        f"Macro F1 improvement: "
        f"{best_metrics['macro_f1_improvement']:+.4f}"

    )

    print(

        f"Model size: "
        f"{model_size_mb:.2f} MB"

    )

    print(

        f"Total optimization time: "
        f"{total_time / 60:.2f} minutes"

    )

    print(
        "\nModel saved to:",
        BEST_MODEL_PATH
    )

    print(
        "Reports saved to:",
        OPTIMIZATION_OUTPUT_DIR
    )

    print("\n" + "=" * 65)

    print("MODEL OPTIMIZATION COMPLETED")

    print("=" * 65)

    return best_metrics


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "Advanced LegalAI model "
            "optimization."
        )

    )

    parser.add_argument(

        "--quick",

        action="store_true",

        help=(
            "Run a smaller set of "
            "optimization experiments."
        )

    )

    args = parser.parse_args()

    optimize_models(

        quick=args.quick

    )
