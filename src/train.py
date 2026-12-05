
"""
train.py

LegalAI-LSTM V2 deep learning training pipeline.

Features:
- LSTM and BiLSTM training
- Balanced class weights
- Validation Macro F1 monitoring
- Early stopping
- Model checkpointing
- Learning rate reduction
- Performance evaluation
- Training visualization
- Model and report saving

The test dataset remains reserved
for final evaluation.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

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

from tensorflow.keras.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
    TerminateOnNaN
)

from model import build_model

from config import (
    RANDOM_STATE,
    CLASS_NAMES,
    NUM_CLASSES,
    VOCAB_SIZE,
    MAX_LENGTH,
    BATCH_SIZE,
    EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MODEL_DIR,
    OUTPUT_DIR,
    LSTM_MODEL_PATH,
    BILSTM_MODEL_PATH,
    create_directories
)


# ==========================================
# FILE PATHS
# ==========================================

PREPROCESSED_DATA_PATH = (
    OUTPUT_DIR / "preprocessed_data.npz"
)

TRAINING_OUTPUT_DIR = (
    OUTPUT_DIR / "deep_learning"
)


# ==========================================
# LOAD PREPROCESSED DATA
# ==========================================

def load_preprocessed_data():

    if not PREPROCESSED_DATA_PATH.exists():

        raise FileNotFoundError(
            "Preprocessed arrays not found. "
            "Run src/preprocessing.py first."
        )

    with np.load(
        PREPROCESSED_DATA_PATH,
        allow_pickle=False
    ) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]

        y_train = data["y_train"]
        y_val = data["y_val"]

    for name, X, y in [

        ("Training", X_train, y_train),
        ("Validation", X_val, y_val)

    ]:

        if X.ndim != 2:

            raise ValueError(
                f"{name}: invalid input dimensions."
            )

        if X.shape[1] != MAX_LENGTH:

            raise ValueError(
                f"{name}: incorrect sequence length."
            )

        if len(X) != len(y):

            raise ValueError(
                f"{name}: input and label mismatch."
            )

        if X.min() < 0 or X.max() >= VOCAB_SIZE:

            raise ValueError(
                f"{name}: invalid token index."
            )

        if set(np.unique(y)) != set(
            range(NUM_CLASSES)
        ):

            raise ValueError(
                f"{name}: unexpected labels."
            )

    return (
        X_train,
        X_val,
        y_train,
        y_val
    )


# ==========================================
# CLASS WEIGHT CALCULATION
# ==========================================

def calculate_class_weights(y_train):

    classes = np.arange(NUM_CLASSES)

    weights = compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y_train

    )

    class_weights = {

        int(label): float(weight)

        for label, weight in zip(
            classes,
            weights
        )

    }

    print("\nCLASS WEIGHTS")

    for label, weight in class_weights.items():

        print(
            f"{CLASS_NAMES[label]}: "
            f"{weight:.4f}"
        )

    return class_weights


# ==========================================
# VALIDATION MACRO F1 CALLBACK
# ==========================================

class ValidationMacroF1(Callback):

    def __init__(self, X_val, y_val):

        super().__init__()

        self.X_val = X_val
        self.y_val = y_val

    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        if logs is None:

            logs = {}

        probabilities = self.model.predict(

            self.X_val,

            batch_size=BATCH_SIZE,

            verbose=0

        )

        predictions = np.argmax(

            probabilities,

            axis=1

        )

        macro_f1 = f1_score(

            self.y_val,

            predictions,

            labels=np.arange(NUM_CLASSES),

            average="macro",

            zero_division=0

        )

        weighted_f1 = f1_score(

            self.y_val,

            predictions,

            labels=np.arange(NUM_CLASSES),

            average="weighted",

            zero_division=0

        )

        logs["val_macro_f1"] = float(
            macro_f1
        )

        logs["val_weighted_f1"] = float(
            weighted_f1
        )

        print(
            f"\nValidation Macro F1: "
            f"{macro_f1:.4f}"
        )

        print(
            f"Validation Weighted F1: "
            f"{weighted_f1:.4f}"
        )


# ==========================================
# CREATE CALLBACKS
# ==========================================

def create_callbacks(
    X_val,
    y_val,
    model_path,
    output_dir
):

    callbacks = [

        ValidationMacroF1(
            X_val,
            y_val
        ),

        ModelCheckpoint(

            filepath=str(model_path),

            monitor="val_macro_f1",

            mode="max",

            save_best_only=True,

            verbose=1

        ),

        EarlyStopping(

            monitor="val_macro_f1",

            mode="max",

            patience=EARLY_STOPPING_PATIENCE,

            restore_best_weights=True,

            verbose=1

        ),

        ReduceLROnPlateau(

            monitor="val_macro_f1",

            mode="max",

            factor=0.5,

            patience=2,

            min_lr=1e-6,

            verbose=1

        ),

        CSVLogger(

            str(
                output_dir / "training_log.csv"
            ),

            append=False

        ),

        TerminateOnNaN()

    ]

    return callbacks


# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

def save_training_history(
    history,
    output_dir
):

    history_dict = {

        key: [

            float(value)

            for value in values

        ]

        for key, values
        in history.history.items()

    }

    history_path = (
        output_dir / "history.json"
    )

    history_path.write_text(

        json.dumps(
            history_dict,
            indent=4
        ),

        encoding="utf-8"

    )

    history_df = pd.DataFrame(
        history_dict
    )

    history_df.insert(

        0,

        "epoch",

        np.arange(
            1,
            len(history_df) + 1
        )

    )

    history_df.to_csv(

        output_dir / "history.csv",

        index=False

    )

    return history_dict


# ==========================================
# TRAINING VISUALIZATION
# ==========================================

def save_training_plots(
    history,
    output_dir,
    model_type
):

    epochs = range(

        1,

        len(history["loss"]) + 1

    )

    # Accuracy graph

    plt.figure(figsize=(10, 6))

    plt.plot(

        epochs,

        history["accuracy"],

        label="Training Accuracy"

    )

    plt.plot(

        epochs,

        history["val_accuracy"],

        label="Validation Accuracy"

    )

    plt.title(
        f"{model_type.upper()} Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        output_dir / "accuracy.png",

        dpi=200

    )

    plt.close()

    # Loss graph

    plt.figure(figsize=(10, 6))

    plt.plot(

        epochs,

        history["loss"],

        label="Training Loss"

    )

    plt.plot(

        epochs,

        history["val_loss"],

        label="Validation Loss"

    )

    plt.title(
        f"{model_type.upper()} Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        output_dir / "loss.png",

        dpi=200

    )

    plt.close()

    # F1 score graph

    plt.figure(figsize=(10, 6))

    plt.plot(

        epochs,

        history["val_macro_f1"],

        label="Validation Macro F1"

    )

    plt.plot(

        epochs,

        history["val_weighted_f1"],

        label="Validation Weighted F1"

    )

    plt.title(
        f"{model_type.upper()} F1 Scores"
    )

    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")

    plt.ylim(0, 1)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        output_dir / "f1_scores.png",

        dpi=200

    )

    plt.close()


# ==========================================
# CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
    y_true,
    y_pred,
    output_dir,
    model_type
):

    matrix = confusion_matrix(

        y_true,

        y_pred,

        labels=np.arange(NUM_CLASSES)

    )

    matrix_df = pd.DataFrame(

        matrix,

        index=CLASS_NAMES,

        columns=CLASS_NAMES

    )

    matrix_df.to_csv(

        output_dir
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

        f"{model_type.upper()} "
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

        output_dir
        / "confusion_matrix.png",

        dpi=200

    )

    plt.close()


# ==========================================
# EVALUATE BEST MODEL
# ==========================================

def evaluate_model(

    model,

    X_val,

    y_val,

    output_dir,

    model_type

):

    probabilities = model.predict(

        X_val,

        batch_size=BATCH_SIZE,

        verbose=1

    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Model produced invalid predictions."
        )

    predictions = np.argmax(

        probabilities,

        axis=1

    )

    labels = np.arange(NUM_CLASSES)

    metrics = {

        "model": model_type,

        "evaluation_dataset": "validation",

        "accuracy": float(

            accuracy_score(
                y_val,
                predictions
            )

        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(
                y_val,
                predictions
            )

        ),

        "macro_precision": float(

            precision_score(

                y_val,

                predictions,

                labels=labels,

                average="macro",

                zero_division=0

            )

        ),

        "macro_recall": float(

            recall_score(

                y_val,

                predictions,

                labels=labels,

                average="macro",

                zero_division=0

            )

        ),

        "macro_f1": float(

            f1_score(

                y_val,

                predictions,

                labels=labels,

                average="macro",

                zero_division=0

            )

        ),

        "weighted_f1": float(

            f1_score(

                y_val,

                predictions,

                labels=labels,

                average="weighted",

                zero_division=0

            )

        ),

        "test_dataset_used": False

    }

    report = classification_report(

        y_val,

        predictions,

        labels=labels,

        target_names=CLASS_NAMES,

        zero_division=0

    )

    print("\nCLASSIFICATION REPORT\n")

    print(report)

    (
        output_dir
        / "classification_report.txt"
    ).write_text(

        report,

        encoding="utf-8"

    )

    report_dict = classification_report(

        y_val,

        predictions,

        labels=labels,

        target_names=CLASS_NAMES,

        output_dict=True,

        zero_division=0

    )

    (
        output_dir
        / "classification_report.json"
    ).write_text(

        json.dumps(
            report_dict,
            indent=4
        ),

        encoding="utf-8"

    )

    save_confusion_matrix(

        y_val,

        predictions,

        output_dir,

        model_type

    )

    return metrics


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def train_model(
    model_type="lstm",
    epochs=EPOCHS
):

    create_directories()

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    output_dir = (

        TRAINING_OUTPUT_DIR
        / model_type

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    if model_type == "lstm":

        model_path = LSTM_MODEL_PATH

    elif model_type == "bilstm":

        model_path = BILSTM_MODEL_PATH

    else:

        raise ValueError(
            "Unsupported model type."
        )

    # Use a temporary checkpoint so that an
    # interrupted run does not overwrite the
    # previously completed model.

    checkpoint_path = (

        output_dir
        / "best_checkpoint.keras"

    )

    if checkpoint_path.exists():

        checkpoint_path.unlink()

    print("=" * 60)

    print(
        f"LEGAL AI - {model_type.upper()} TRAINING"
    )

    print("=" * 60)

    # 1. Load data

    print("\n1. LOADING PREPROCESSED DATA")

    (
        X_train,
        X_val,
        y_train,
        y_val

    ) = load_preprocessed_data()

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)

    print(
        "Test dataset reserved "
        "for final evaluation."
    )

    # 2. Class weights

    print("\n2. CALCULATING CLASS WEIGHTS")

    class_weights = (
        calculate_class_weights(y_train)
    )

    (
        output_dir / "class_weights.json"
    ).write_text(

        json.dumps(
            class_weights,
            indent=4
        ),

        encoding="utf-8"

    )

    # 3. Build model

    print("\n3. BUILDING MODEL")

    model = build_model(model_type)

    model.summary()

    # 4. Create callbacks

    print("\n4. CONFIGURING CALLBACKS")

    callbacks = create_callbacks(

        X_val,

        y_val,

        checkpoint_path,

        output_dir

    )

    # 5. Training

    print("\n5. STARTING MODEL TRAINING")

    print("Maximum epochs:", epochs)
    print("Batch size:", BATCH_SIZE)

    start_time = time.perf_counter()

    history = model.fit(

        X_train,

        y_train,

        validation_data=(
            X_val,
            y_val
        ),

        epochs=epochs,

        batch_size=BATCH_SIZE,

        class_weight=class_weights,

        callbacks=callbacks,

        shuffle=True,

        verbose=1

    )

    training_time = (

        time.perf_counter()
        - start_time

    )

    # 6. Save history

    print("\n6. SAVING TRAINING HISTORY")

    history_dict = save_training_history(

        history,

        output_dir

    )

    save_training_plots(

        history_dict,

        output_dir,

        model_type

    )

    # 7. Reload best checkpoint

    print("\n7. LOADING BEST CHECKPOINT")

    if not checkpoint_path.exists():

        raise RuntimeError(
            "No valid model checkpoint was saved."
        )

    best_model = tf.keras.models.load_model(

        str(checkpoint_path),

        compile=False,

        safe_mode=True

    )

    # 8. Evaluate validation dataset

    print("\n8. EVALUATING BEST MODEL")

    metrics = evaluate_model(

        best_model,

        X_val,

        y_val,

        output_dir,

        model_type

    )

    # 9. Save final model

    print("\n9. SAVING FINAL MODEL")

    best_model.save(
        str(model_path)
    )

    model_size_mb = (

        model_path.stat().st_size
        / (1024 * 1024)

    )

    # Verify saved model can be reloaded

    reloaded_model = tf.keras.models.load_model(

        str(model_path),

        compile=False,

        safe_mode=True

    )

    original_prediction = best_model(

        X_val[:5],

        training=False

    ).numpy()

    reloaded_prediction = reloaded_model(

        X_val[:5],

        training=False

    ).numpy()

    np.testing.assert_allclose(

        original_prediction,

        reloaded_prediction,

        atol=1e-6,

        rtol=1e-5

    )

    print("Saved model reload test passed.")

    # 10. Save final metrics

    best_epoch = int(

        np.argmax(
            history_dict["val_macro_f1"]
        ) + 1

    )

    metrics.update({

        "best_epoch": best_epoch,

        "epochs_completed": len(
            history_dict["loss"]
        ),

        "training_time_seconds": round(
            training_time,
            2
        ),

        "model_size_mb": round(
            model_size_mb,
            4
        ),

        "selection_metric": "macro_f1"

    })

    (
        output_dir / "metrics.json"
    ).write_text(

        json.dumps(
            metrics,
            indent=4
        ),

        encoding="utf-8"

    )

    print("\n" + "=" * 60)

    print("FINAL MODEL PERFORMANCE")

    print("=" * 60)

    print("Model:", model_type.upper())

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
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
        "Best epoch:",
        metrics["best_epoch"]
    )

    print(
        "Epochs completed:",
        metrics["epochs_completed"]
    )

    print(
        f"Training time: "
        f"{training_time / 60:.2f} minutes"
    )

    print(
        f"Model size: "
        f"{model_size_mb:.2f} MB"
    )

    print("\nModel saved to:", model_path)

    print("Reports saved to:", output_dir)

    print("\n" + "=" * 60)

    print("MODEL TRAINING COMPLETED")

    print("=" * 60)

    return metrics


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "Train LegalAI-LSTM V2 models."
        )

    )

    parser.add_argument(

        "--model",

        choices=["lstm", "bilstm"],

        default="lstm",

        help="Model architecture to train."

    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=EPOCHS,

        help="Maximum training epochs."

    )

    args = parser.parse_args()

    if args.epochs < 1:

        parser.error(
            "Epochs must be at least 1."
        )

    train_model(

        model_type=args.model,

        epochs=args.epochs

    )
