
"""
test_model_architecture.py

Verifies padding-mask handling for
LegalAI-LSTM V2 architectures.
"""

import numpy as np
import tensorflow as tf

from model import build_model

from config import (
    MAX_LENGTH,
    NUM_CLASSES
)


def test_padding_mask(model_type):

    print("\n" + "=" * 60)
    print(f"TESTING: {model_type.upper()}")
    print("=" * 60)

    model = build_model(model_type)

    # Identical meaningful tokens
    tokens = [12, 45, 87, 23, 109, 56]

    # Padding at the end
    post_padded = np.zeros(
        (1, MAX_LENGTH),
        dtype=np.int32
    )

    post_padded[0, :len(tokens)] = tokens

    # Padding at the beginning
    pre_padded = np.zeros(
        (1, MAX_LENGTH),
        dtype=np.int32
    )

    pre_padded[0, -len(tokens):] = tokens

    # Obtain predictions
    post_prediction = model(
        post_padded,
        training=False
    ).numpy()

    pre_prediction = model(
        pre_padded,
        training=False
    ).numpy()

    # Validate output shapes
    assert post_prediction.shape == (
        1, NUM_CLASSES
    )

    assert pre_prediction.shape == (
        1, NUM_CLASSES
    )

    # Validate numerical stability
    assert np.isfinite(
        post_prediction
    ).all()

    assert np.isfinite(
        pre_prediction
    ).all()

    # Validate softmax probabilities
    np.testing.assert_allclose(
        post_prediction.sum(axis=1),
        1.0,
        atol=1e-5
    )

    np.testing.assert_allclose(
        pre_prediction.sum(axis=1),
        1.0,
        atol=1e-5
    )

    # Compare predictions
    difference = np.max(
        np.abs(
            post_prediction - pre_prediction
        )
    )

    print(
        "Post-padded input shape:",
        post_padded.shape
    )

    print(
        "Pre-padded input shape:",
        pre_padded.shape
    )

    print(
        "Prediction shape:",
        post_prediction.shape
    )

    print(
        "Maximum prediction difference:",
        f"{difference:.10f}"
    )

    mask_passed = np.allclose(
        post_prediction,
        pre_prediction,
        atol=1e-6,
        rtol=1e-5
    )

    if mask_passed:

        print("Padding mask test: PASSED")

    else:

        print("Padding mask test: FAILED")

    return mask_passed


if __name__ == "__main__":

    print("=" * 60)
    print("LEGAL AI - PADDING MASK VALIDATION")
    print("=" * 60)

    results = {}

    for model_type in ["lstm", "bilstm"]:

        tf.keras.backend.clear_session()

        results[model_type] = (
            test_padding_mask(model_type)
        )

    print("\n" + "=" * 60)
    print("FINAL VALIDATION RESULTS")
    print("=" * 60)

    for model_type, passed in results.items():

        status = "PASSED" if passed else "FAILED"

        print(
            f"{model_type.upper()}: {status}"
        )

    if all(results.values()):

        print("\nALL PADDING MASK TESTS PASSED")

    else:

        raise RuntimeError(
            "Padding mask validation failed."
        )
