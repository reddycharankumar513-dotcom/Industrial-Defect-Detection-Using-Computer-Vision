"""
Unit and integration tests for Model Evaluation and Diagnostics Module.
"""

from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf

from evaluate import evaluate_dataset
from generate_sample_data import generate_synthetic_dataset
from train import build_model


def test_evaluate_dataset_synthetic(tmp_path):
    # Setup miniature dataset
    data_root = tmp_path / "test_data"
    generate_synthetic_dataset(
        output_dir=str(data_root),
        num_train=4,
        num_val=4,
        num_test=6,
        img_size=(128, 128),
        seed=99
    )

    test_dir = data_root / "test"

    # Build and dummy-fit model
    model, _ = build_model(img_size=128, num_classes=2, is_binary=True, weights_choice="none")

    labels_meta = {
        "classes": ["defect", "good"],
        "class_to_idx": {"defect": 0, "good": 1},
        "is_binary": True,
        "input_shape": [128, 128, 3],
        "default_threshold": 0.5
    }

    out_dir = tmp_path / "eval_out"
    results = evaluate_dataset(
        model=model,
        data_dir=test_dir,
        labels_meta=labels_meta,
        threshold=0.5,
        batch_size=2,
        output_dir=out_dir
    )

    # Assertions on metrics structure
    assert "accuracy" in results
    assert "precision_macro" in results
    assert "recall_macro" in results
    assert "f1_macro" in results
    assert "confusion_matrix" in results
    assert results["total_samples"] == 6

    # Verify generated artifacts
    assert (out_dir / "eval_metrics.json").exists()
    assert (out_dir / "confusion_matrix.png").exists()


def test_evaluate_single_class_edge_case(tmp_path):
    # Test handling when evaluation folder only has 1 class (ROC-AUC edge case)
    single_class_dir = tmp_path / "single_test"
    (single_class_dir / "good").mkdir(parents=True)
    # Put a dummy image in 'good'
    from PIL import Image
    im = Image.new("RGB", (128, 128), color=100)
    im.save(single_class_dir / "good" / "sample1.png")

    model, _ = build_model(img_size=128, num_classes=2, is_binary=True, weights_choice="none")
    labels_meta = {
        "classes": ["defect", "good"],
        "is_binary": True,
        "input_shape": [128, 128, 3]
    }

    # Should not crash on ROC-AUC calculation when only 1 class is present
    results = evaluate_dataset(
        model=model,
        data_dir=single_class_dir,
        labels_meta=labels_meta,
        threshold=0.5,
        output_dir=tmp_path / "single_eval"
    )
    assert results["roc_auc"] is None
    assert "ROC-AUC undefined" in results["roc_auc_note"]
