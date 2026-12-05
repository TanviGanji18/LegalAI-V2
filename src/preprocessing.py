
"""
preprocessing.py

Leakage-safe text preprocessing for LegalAI-LSTM V2.

The tokenizer is fitted exclusively on training data.
Validation data uses the same fitted tokenizer.
Test data is reserved for final evaluation.
"""

import json
import hashlib

import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.text import (
    Tokenizer,
    tokenizer_from_json
)

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)

from config import (
    MODEL_VERSION,
    RANDOM_STATE,
    TEXT_COLUMN,
    LABEL_COLUMN,
    CLASS_NAMES,
    NUM_CLASSES,
    VOCAB_SIZE,
    MAX_LENGTH,
    OOV_TOKEN,
    PADDING_TYPE,
    TRUNCATING_TYPE,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    MODEL_DIR,
    OUTPUT_DIR,
    TOKENIZER_PATH,
    LABEL_ENCODER_PATH,
    MODEL_CONFIG_PATH,
    create_directories
)


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def clean_text(text):

    if not isinstance(text, str):

        raise TypeError(
            "Input text must be a string."
        )

    return " ".join(
        text.lower().split()
    )


# ==========================================
# LOAD DATASET SPLIT
# ==========================================

def load_split(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Run train_test_split.py first."
        )

    df = pd.read_csv(file_path)

    required_columns = {
        TEXT_COLUMN,
        LABEL_COLUMN
    }

    if not required_columns.issubset(df.columns):

        raise ValueError(
            "Required dataset columns are missing."
        )

    if df[
        [TEXT_COLUMN, LABEL_COLUMN]
    ].isnull().any().any():

        raise ValueError(
            "Dataset contains missing text or labels."
        )

    invalid_labels = (
        set(df[LABEL_COLUMN])
        - set(CLASS_NAMES)
    )

    if invalid_labels:

        raise ValueError(
            f"Invalid labels: {invalid_labels}"
        )

    texts = [
        clean_text(text)
        for text in df[TEXT_COLUMN]
    ]

    if any(not text for text in texts):

        raise ValueError(
            "Dataset contains empty text."
        )

    labels = df[LABEL_COLUMN].tolist()

    return texts, labels


# ==========================================
# CREATE TOKENIZER
# ==========================================

def fit_tokenizer(train_texts):

    tokenizer = Tokenizer(

        num_words=VOCAB_SIZE,

        oov_token=OOV_TOKEN,

        lower=False,

        filters="\t\n"

    )

    # Fit exclusively on training data
    tokenizer.fit_on_texts(train_texts)

    return tokenizer


# ==========================================
# TEXT TO NUMERICAL SEQUENCES
# ==========================================

def transform_texts(
    texts,
    tokenizer,
    max_length=MAX_LENGTH
):

    cleaned_texts = [
        clean_text(text)
        for text in texts
    ]

    sequences = tokenizer.texts_to_sequences(
        cleaned_texts
    )

    padded_sequences = pad_sequences(

        sequences,

        maxlen=max_length,

        padding=PADDING_TYPE,

        truncating=TRUNCATING_TYPE,

        dtype="int32",

        value=0

    )

    return padded_sequences


# ==========================================
# LABEL ENCODING
# ==========================================

def create_label_mapping():

    return {

        label: index

        for index, label
        in enumerate(CLASS_NAMES)

    }


def encode_labels(labels, label_mapping):

    invalid_labels = (
        set(labels) - set(label_mapping)
    )

    if invalid_labels:

        raise ValueError(
            f"Unknown labels: {invalid_labels}"
        )

    return np.array(

        [
            label_mapping[label]
            for label in labels
        ],

        dtype=np.int32

    )


# ==========================================
# TOKENIZATION STATISTICS
# ==========================================

def calculate_token_statistics(
    texts,
    tokenizer
):

    sequences = tokenizer.texts_to_sequences(
        texts
    )

    lengths = np.array(

        [len(sequence) for sequence in sequences],

        dtype=np.int64

    )

    oov_index = tokenizer.word_index.get(
        OOV_TOKEN
    )

    total_tokens = int(lengths.sum())

    oov_count = sum(

        sequence.count(oov_index)

        for sequence in sequences

    )

    return {

        "total_documents": len(texts),

        "total_tokens": total_tokens,

        "average_tokens": round(
            float(lengths.mean()), 2
        ),

        "median_tokens": float(
            np.median(lengths)
        ),

        "maximum_tokens": int(
            lengths.max()
        ),

        "documents_truncated": int(
            (lengths > MAX_LENGTH).sum()
        ),

        "sequence_coverage_percentage": round(

            float(
                (lengths <= MAX_LENGTH).mean()
                * 100
            ),

            2

        ),

        "oov_tokens": int(oov_count),

        "oov_percentage": round(

            oov_count / max(total_tokens, 1)
            * 100,

            2

        )

    }


# ==========================================
# SAVE PREPROCESSING ARTIFACTS
# ==========================================

def save_artifacts(
    tokenizer,
    label_mapping
):

    create_directories()

    # Save tokenizer as JSON
    TOKENIZER_PATH.write_text(

        tokenizer.to_json(),

        encoding="utf-8"

    )

    # Save label mapping as JSON
    label_data = {

        "class_names": CLASS_NAMES,

        "label_to_id": label_mapping,

        "id_to_label": {

            str(index): label

            for label, index
            in label_mapping.items()

        }

    }

    LABEL_ENCODER_PATH.write_text(

        json.dumps(label_data, indent=4),

        encoding="utf-8"

    )

    # Save model preprocessing configuration
    model_config = {

        "model_version": MODEL_VERSION,

        "random_state": RANDOM_STATE,

        "vocab_size": VOCAB_SIZE,

        "max_length": MAX_LENGTH,

        "num_classes": NUM_CLASSES,

        "oov_token": OOV_TOKEN,

        "padding": PADDING_TYPE,

        "truncating": TRUNCATING_TYPE,

        "text_normalization":
            "lowercase_and_whitespace",

        "tokenizer_fitted_on":
            "training_data_only",

        "training_data_sha256":

            hashlib.sha256(
                TRAIN_DATA_PATH.read_bytes()
            ).hexdigest()

    }

    MODEL_CONFIG_PATH.write_text(

        json.dumps(model_config, indent=4),

        encoding="utf-8"

    )


# ==========================================
# LOAD SAVED ARTIFACTS
# ==========================================

def load_artifacts():

    required_files = [

        TOKENIZER_PATH,

        LABEL_ENCODER_PATH,

        MODEL_CONFIG_PATH

    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing artifact: {file_path}"
            )

    tokenizer = tokenizer_from_json(

        TOKENIZER_PATH.read_text(
            encoding="utf-8"
        )

    )

    label_data = json.loads(

        LABEL_ENCODER_PATH.read_text(
            encoding="utf-8"
        )

    )

    model_config = json.loads(

        MODEL_CONFIG_PATH.read_text(
            encoding="utf-8"
        )

    )

    return tokenizer, label_data, model_config


# ==========================================
# MAIN PREPROCESSING PIPELINE
# ==========================================

def preprocess_data():

    create_directories()

    print("=" * 60)
    print("LEGAL AI - TEXT PREPROCESSING")
    print("=" * 60)

    # 1. Load training and validation datasets
    train_texts, train_labels = load_split(
        TRAIN_DATA_PATH
    )

    val_texts, val_labels = load_split(
        VAL_DATA_PATH
    )

    print("\n1. DATASET LOADING")

    print(
        "Training documents:",
        len(train_texts)
    )

    print(
        "Validation documents:",
        len(val_texts)
    )

    print(
        "Test dataset reserved for final evaluation."
    )

    # 2. Fit tokenizer
    print("\n2. TOKENIZER TRAINING")

    tokenizer = fit_tokenizer(train_texts)

    print(
        "Tokenizer fitted on training data only."
    )

    print(
        "Unique vocabulary entries:",
        len(tokenizer.word_index)
    )

    print(
        "Configured vocabulary size:",
        VOCAB_SIZE
    )

    print(
        "Effective vocabulary size:",
        min(
            VOCAB_SIZE,
            len(tokenizer.word_index) + 1
        )
    )

    # 3. Convert texts into sequences
    print("\n3. TEXT SEQUENCE GENERATION")

    X_train = transform_texts(
        train_texts,
        tokenizer
    )

    X_val = transform_texts(
        val_texts,
        tokenizer
    )

    print("X_train shape:", X_train.shape)

    print("X_val shape:", X_val.shape)

    # 4. Encode labels
    print("\n4. LABEL ENCODING")

    label_mapping = create_label_mapping()

    y_train = encode_labels(
        train_labels,
        label_mapping
    )

    y_val = encode_labels(
        val_labels,
        label_mapping
    )

    print("y_train shape:", y_train.shape)

    print("y_val shape:", y_val.shape)

    print("\nLabel mapping:")

    for label, index in label_mapping.items():

        print(f"{label}: {index}")

    # 5. Validate arrays
    print("\n5. PREPROCESSING VALIDATION")

    assert X_train.shape == (
        len(train_texts),
        MAX_LENGTH
    )

    assert X_val.shape == (
        len(val_texts),
        MAX_LENGTH
    )

    assert len(X_train) == len(y_train)

    assert len(X_val) == len(y_val)

    assert X_train.min() >= 0

    assert X_val.min() >= 0

    assert X_train.max() < VOCAB_SIZE

    assert X_val.max() < VOCAB_SIZE

    assert set(y_train) == set(
        range(NUM_CLASSES)
    )

    assert set(y_val) == set(
        range(NUM_CLASSES)
    )

    print("All preprocessing checks passed.")

    # 6. Tokenization statistics
    print("\n6. TOKENIZATION STATISTICS")

    train_stats = calculate_token_statistics(

        train_texts,

        tokenizer

    )

    val_stats = calculate_token_statistics(

        val_texts,

        tokenizer

    )

    print("\nTraining statistics:")

    for key, value in train_stats.items():

        print(f"{key}: {value}")

    print("\nValidation statistics:")

    for key, value in val_stats.items():

        print(f"{key}: {value}")

    # 7. Save numerical arrays
    print("\n7. SAVING PREPROCESSED ARRAYS")

    arrays_path = (
        OUTPUT_DIR / "preprocessed_data.npz"
    )

    np.savez_compressed(

        arrays_path,

        X_train=X_train,

        X_val=X_val,

        y_train=y_train,

        y_val=y_val

    )

    print("Arrays saved to:", arrays_path)

    # 8. Save preprocessing artifacts
    print("\n8. SAVING ARTIFACTS")

    save_artifacts(
        tokenizer,
        label_mapping
    )

    print("Tokenizer:", TOKENIZER_PATH)

    print("Labels:", LABEL_ENCODER_PATH)

    print("Configuration:", MODEL_CONFIG_PATH)

    # 9. Save preprocessing report
    report = {

        "vocab_size": VOCAB_SIZE,

        "max_length": MAX_LENGTH,

        "number_of_classes": NUM_CLASSES,

        "training_shape": list(
            X_train.shape
        ),

        "validation_shape": list(
            X_val.shape
        ),

        "training_statistics": train_stats,

        "validation_statistics": val_stats,

        "test_data_processed": False

    }

    report_path = (
        OUTPUT_DIR / "preprocessing_report.json"
    )

    report_path.write_text(

        json.dumps(report, indent=4),

        encoding="utf-8"

    )

    # 10. Verify saved tokenizer
    print("\n9. ARTIFACT RELOAD TEST")

    loaded_tokenizer, loaded_labels, loaded_config = (
        load_artifacts()
    )

    original_sample = transform_texts(

        train_texts[:5],

        tokenizer

    )

    reloaded_sample = transform_texts(

        train_texts[:5],

        loaded_tokenizer

    )

    if not np.array_equal(

        original_sample,

        reloaded_sample

    ):

        raise ValueError(
            "Tokenizer reload verification failed."
        )

    assert loaded_labels["class_names"] == CLASS_NAMES

    assert loaded_config["max_length"] == MAX_LENGTH

    print("Saved tokenizer verified successfully.")

    print("\n" + "=" * 60)
    print("TEXT PREPROCESSING COMPLETED")
    print("=" * 60)

    print("\nArtifacts saved to:", MODEL_DIR)

    print("Reports saved to:", OUTPUT_DIR)

    return X_train, X_val, y_train, y_val


if __name__ == "__main__":

    preprocess_data()
