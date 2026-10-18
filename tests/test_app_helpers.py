"""
Unit tests for App inference helpers, thresholding, and CSV formatting.
"""

import numpy as np
import pytest
import tensorflow as tf

from app import predict_single_array
from train import build_model


def test_predict_single_array_binary_thresholding():
    # Construct a dummy model
    model, _ = build_model(img_size=128, num_classes=2, is_binary=True, weights_choice="none")
    labels_meta = {
        "classes": ["defect", "good"],
        "is_binary": True,
        "default_threshold": 0.5
    }

    dummy_batch = np.zeros((1, 128, 128, 3), dtype=np.float32)

    # Test with standard threshold 0.5
    res = predict_single_array(model, dummy_batch, labels_meta, threshold=0.5)
    assert res["pred_class"] in ["defect", "good"]
    assert "defect" in res["probabilities"]
    assert "good" in res["probabilities"]
    assert 0.0 <= res["confidence"] <= 1.0

    # Test with extreme threshold 0.99 (almost always defect unless confident good)
    res_high = predict_single_array(model, dummy_batch, labels_meta, threshold=0.9999)
    # With threshold 0.9999, P(good) is almost certainly < 0.9999 so prediction should be defect
    assert res_high["pred_class"] == "defect"


def test_predict_single_array_multiclass():
    model, _ = build_model(img_size=128, num_classes=3, is_binary=False, weights_choice="none")
    labels_meta = {
        "classes": ["crack", "scratch", "good"],
        "is_binary": False
    }

    dummy_batch = np.zeros((1, 128, 128, 3), dtype=np.float32)
    res = predict_single_array(model, dummy_batch, labels_meta)
    assert res["pred_class"] in ["crack", "scratch", "good"]
    assert len(res["probabilities"]) == 3
