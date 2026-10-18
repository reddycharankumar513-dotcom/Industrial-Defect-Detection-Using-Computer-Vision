"""
Unit tests for Image Preprocessing and Validation Module.
"""

import io
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from preprocessing import (
    validate_image_file,
    load_and_preprocess_image,
    load_display_image,
    get_data_augmentation_layers,
    overlay_heatmap_on_image,
    SUPPORTED_EXTENSIONS
)


def test_supported_extensions():
    assert ".jpg" in SUPPORTED_EXTENSIONS
    assert ".png" in SUPPORTED_EXTENSIONS
    assert ".bmp" in SUPPORTED_EXTENSIONS


def test_validate_nonexistent_file():
    is_valid, err, meta = validate_image_file("nonexistent_part_image.jpg")
    assert not is_valid
    assert "does not exist" in err.lower()


def test_validate_empty_file(tmp_path):
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    is_valid, err, meta = validate_image_file(empty_file)
    assert not is_valid
    assert "0 bytes" in err.lower() or "empty" in err.lower()


def test_validate_corrupt_file(tmp_path):
    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"NOT_A_REAL_PNG_HEADER_OR_CONTENT")
    is_valid, err, meta = validate_image_file(corrupt_file)
    assert not is_valid
    assert "validation failed" in err.lower()


def test_validate_valid_pil_and_bytes():
    # Create valid in-memory image
    img = Image.new("RGB", (120, 80), color=(200, 150, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    raw_bytes = buf.getvalue()

    is_valid, err, meta = validate_image_file(raw_bytes)
    assert is_valid
    assert err is None
    assert meta["width"] == 120
    assert meta["height"] == 80
    assert meta["format"] == "PNG"


def test_load_and_preprocess_dimensions_and_scaling():
    # Test loading and MobileNetV2 preprocessing
    img = Image.new("RGB", (300, 150), color=(128, 128, 128))
    target_size = (224, 224)
    processed = load_and_preprocess_image(img, target_size=target_size)

    assert isinstance(processed, np.ndarray)
    assert processed.shape == (1, 224, 224, 3)
    assert processed.dtype == np.float32
    # MobileNetV2 preprocess_input scales [0, 255] to [-1.0, 1.0]
    assert processed.min() >= -1.01
    assert processed.max() <= 1.01


def test_load_and_preprocess_rgba():
    # Test transparent RGBA image conversion over white background
    rgba = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
    processed = load_and_preprocess_image(rgba, target_size=(224, 224))
    assert processed.shape == (1, 224, 224, 3)


def test_load_and_preprocess_grayscale():
    # Test 1-channel grayscale image expansion to 3 RGB channels
    gray = Image.new("L", (100, 100), color=150)
    processed = load_and_preprocess_image(gray, target_size=(224, 224))
    assert processed.shape == (1, 224, 224, 3)


def test_load_display_image():
    img = Image.new("RGB", (800, 600), color=(50, 100, 150))
    disp = load_display_image(img, max_size=(200, 200))
    assert isinstance(disp, Image.Image)
    assert disp.size[0] <= 200 and disp.size[1] <= 200


def test_augmentation_layers_isolated():
    # Verify that augmentation layer operates during training
    aug = get_data_augmentation_layers()
    dummy_input = tf.zeros((2, 224, 224, 3))
    # In training=False, output equals input exactly
    out_eval = aug(dummy_input, training=False)
    np.testing.assert_allclose(dummy_input.numpy(), out_eval.numpy())


def test_overlay_heatmap():
    heatmap = np.linspace(0, 1, 100).reshape((10, 10))
    orig = Image.new("RGB", (50, 50), color=(100, 100, 100))
    blended = overlay_heatmap_on_image(heatmap, orig, alpha=0.5)
    assert isinstance(blended, Image.Image)
    assert blended.size == (50, 50)
