
"""
model.py

LegalAI-LSTM V2 deep learning architectures.

Models:
1. Improved LSTM
2. Bidirectional LSTM
"""

import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    LSTM,
    Bidirectional,
    Dense,
    Dropout
)

from tensorflow.keras.optimizers import Adam

from config import (
    RANDOM_STATE,
    VOCAB_SIZE,
    MAX_LENGTH,
    EMBEDDING_DIM,
    LSTM_UNITS,
    DENSE_UNITS,
    DROPOUT_RATE,
    LEARNING_RATE,
    NUM_CLASSES
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_random_seed():

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )


# ==========================================
# COMPILE MODEL
# ==========================================

def compile_model(model):

    model.compile(

        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    return model


# ==========================================
# IMPROVED LSTM
# ==========================================

def build_lstm_model():

    set_random_seed()

    model = Sequential(

        [

            Input(
                shape=(MAX_LENGTH,),
                dtype="int32"
            ),

            Embedding(

                input_dim=VOCAB_SIZE,

                output_dim=EMBEDDING_DIM,

                mask_zero=True,

                name="embedding"

            ),

            LSTM(

                units=LSTM_UNITS,

                return_sequences=False,

                name="lstm"

            ),

            Dropout(
                DROPOUT_RATE
            ),

            Dense(

                DENSE_UNITS,

                activation="relu"

            ),

            Dropout(
                DROPOUT_RATE
            ),

            Dense(

                NUM_CLASSES,

                activation="softmax",

                name="classification"

            )

        ],

        name="LegalAI_LSTM_V2"

    )

    return compile_model(model)


# ==========================================
# BIDIRECTIONAL LSTM
# ==========================================

def build_bilstm_model():

    set_random_seed()

    model = Sequential(

        [

            Input(
                shape=(MAX_LENGTH,),
                dtype="int32"
            ),

            Embedding(

                input_dim=VOCAB_SIZE,

                output_dim=EMBEDDING_DIM,

                mask_zero=True,

                name="embedding"

            ),

            Bidirectional(

                LSTM(

                    units=LSTM_UNITS,

                    return_sequences=False

                ),

                name="bidirectional_lstm"

            ),

            Dropout(
                DROPOUT_RATE
            ),

            Dense(

                DENSE_UNITS,

                activation="relu"

            ),

            Dropout(
                DROPOUT_RATE
            ),

            Dense(

                NUM_CLASSES,

                activation="softmax",

                name="classification"

            )

        ],

        name="LegalAI_BiLSTM_V2"

    )

    return compile_model(model)


# ==========================================
# MODEL FACTORY
# ==========================================

def build_model(model_type="lstm"):

    model_type = model_type.lower().strip()

    if model_type == "lstm":

        return build_lstm_model()

    elif model_type == "bilstm":

        return build_bilstm_model()

    else:

        raise ValueError(

            f"Unsupported model type: {model_type}. "
            "Choose 'lstm' or 'bilstm'."

        )


# ==========================================
# ARCHITECTURE VALIDATION
# ==========================================

def validate_model(model):

    sample_input = tf.ones(

        shape=(2, MAX_LENGTH),

        dtype=tf.int32

    )

    predictions = model(

        sample_input,

        training=False

    )

    expected_shape = (
        2,
        NUM_CLASSES
    )

    if tuple(predictions.shape) != expected_shape:

        raise ValueError(

            f"Unexpected output shape: "
            f"{predictions.shape}"

        )

    tf.debugging.assert_all_finite(

        predictions,

        "Model produced invalid values."

    )

    tf.debugging.assert_near(

        tf.reduce_sum(
            predictions,
            axis=1
        ),

        tf.ones(2),

        atol=1e-5

    )

    print("Input shape:", sample_input.shape)

    print("Output shape:", predictions.shape)

    print(
        "Softmax probability validation passed."
    )

    print(
        "Total parameters:",
        f"{model.count_params():,}"
    )

    print("Architecture validation passed.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print("LEGAL AI - MODEL ARCHITECTURE")

    print("=" * 60)

    print("\n1. IMPROVED LSTM\n")

    lstm_model = build_lstm_model()

    lstm_model.summary()

    validate_model(lstm_model)

    tf.keras.backend.clear_session()

    print("\n2. BIDIRECTIONAL LSTM\n")

    bilstm_model = build_bilstm_model()

    bilstm_model.summary()

    validate_model(bilstm_model)

    print("\n" + "=" * 60)

    print("ALL MODEL ARCHITECTURE CHECKS PASSED")

    print("=" * 60)
