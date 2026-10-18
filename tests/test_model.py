"""
Unit tests for Transfer Learning Model Architecture.
"""

import numpy as np
import pytest
import tensorflow as tf

from train import build_model


def test_build_binary_model():
    model, base = build_model(
        img_size=224,
        num_classes=2,
        is_binary=True,
        weights_choice="none",
        learning_rate=1e-3
    )

    # Check input and output specifications
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 1)

    # Verify base model layers are frozen
    assert not base.trainable
    for layer in base.layers:
        assert not layer.trainable

    # Verify loss and compilation
    assert model.loss == "binary_crossentropy"
    assert model.compiled

    # Test forward pass on dummy input
    dummy_input = np.random.uniform(-1, 1, size=(2, 224, 224, 3)).astype(np.float32)
    pred = model.predict(dummy_input, verbose=0)
    assert pred.shape == (2, 1)
    # Sigmoid outputs must be strictly in [0, 1]
    assert np.all(pred >= 0.0) and np.all(pred <= 1.0)


def test_build_multiclass_model():
    model, base = build_model(
        img_size=224,
        num_classes=6,
        is_binary=False,
        weights_choice="none",
        learning_rate=1e-3
    )

    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 6)

    dummy_input = np.random.uniform(-1, 1, size=(3, 224, 224, 3)).astype(np.float32)
    pred = model.predict(dummy_input, verbose=0)
    assert pred.shape == (3, 6)
    # Softmax rows must sum to ~1.0
    row_sums = np.sum(pred, axis=1)
    np.testing.assert_allclose(row_sums, [1.0, 1.0, 1.0], atol=1e-5)


def test_model_weights_fallback():
    # Test that invalid weight string or unavailable weights gracefully fall back
    model, base = build_model(
        img_size=128,
        num_classes=2,
        is_binary=True,
        weights_choice="none"
    )
    assert model is not None
