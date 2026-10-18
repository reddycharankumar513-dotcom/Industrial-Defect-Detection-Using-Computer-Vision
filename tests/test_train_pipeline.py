"""
Integration tests for Training Pipeline and Dataset Validation.
"""

import json
from pathlib import Path
import pytest
import tensorflow as tf

from train import validate_directories, build_model
from generate_sample_data import generate_synthetic_dataset


def test_validate_directories_missing(tmp_path):
    t_dir = tmp_path / "train"
    v_dir = tmp_path / "val"
    with pytest.raises(FileNotFoundError):
        validate_directories(t_dir, v_dir)


def test_validate_directories_mismatch(tmp_path):
    t_dir = tmp_path / "train"
    v_dir = tmp_path / "val"
    (t_dir / "defect").mkdir(parents=True)
    (t_dir / "good").mkdir(parents=True)
    (v_dir / "defect").mkdir(parents=True)
    (v_dir / "unknown").mkdir(parents=True)

    # Empty folder check or class mismatch check
    with pytest.raises((ValueError, SystemExit)):
        validate_directories(t_dir, v_dir)


def test_end_to_end_training_mini(tmp_path):
    # Generate tiny synthetic dataset
    dataset_dir = tmp_path / "mini_data"
    generate_synthetic_dataset(
        output_dir=str(dataset_dir),
        num_train=8,
        num_val=4,
        num_test=4,
        img_size=(128, 128),
        seed=123
    )

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"

    class_names = validate_directories(train_dir, val_dir)
    assert class_names == ["defect", "good"]

    # Build model with weights="none" for speed
    model, base = build_model(
        img_size=128,
        num_classes=2,
        is_binary=True,
        weights_choice="none",
        learning_rate=1e-3
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(128, 128), batch_size=4, label_mode="binary"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=(128, 128), batch_size=4, label_mode="binary"
    )

    # Train for 1 epoch
    history = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=0)
    assert "accuracy" in history.history

    # Save model
    out_model = tmp_path / "mini_model.keras"
    model.save(str(out_model))
    assert out_model.exists()
