"""
Image Preprocessing and Validation Module for Industrial Defect Detection.

Provides:
- Robust file and byte validation (handling corrupt files, invalid channels, unsupported formats)
- Standardized image loading, RGB normalization, and resizing for MobileNetV2
- Augmentation pipeline strictly isolated for training splits
- Explainability helpers (Grad-CAM coarse attention heatmaps)

Note on Defect Detection vs. Anomaly Localization:
- This system performs image-level classification (predicting whether an entire part is good or defective).
- Grad-CAM heatmaps highlight salient regions influencing the classifier's prediction, but do NOT
  constitute certified pixel-level defect segmentation masks.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Optional, Union, Dict, Any

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# Supported image formats in industrial computer vision inspection
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
DEFAULT_TARGET_SIZE: Tuple[int, int] = (224, 224)


def validate_image_file(image_source: Union[str, Path, bytes, io.BytesIO]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validate whether the input is a readable, non-corrupted, supported image.

    Args:
        image_source: File path, raw bytes, or BytesIO stream.

    Returns:
        Tuple of (is_valid, error_message, metadata_dict)
    """
    metadata: Dict[str, Any] = {}
    try:
        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.exists():
                return False, f"File does not exist: {path}", metadata
            if path.stat().st_size == 0:
                return False, f"File is empty (0 bytes): {path.name}", metadata
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                return False, f"Unsupported extension '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}", metadata

            metadata["filename"] = path.name
            metadata["filesize_bytes"] = path.stat().st_size

            with Image.open(path) as img:
                img.verify()
            # Reopen after verify() to inspect properties (verify closes or invalidates the handle)
            with Image.open(path) as img:
                metadata["format"] = img.format
                metadata["mode"] = img.mode
                metadata["width"], metadata["height"] = img.size
                if img.width <= 0 or img.height <= 0:
                    return False, "Invalid image dimensions (<= 0)", metadata

        elif isinstance(image_source, (bytes, io.BytesIO)):
            stream = io.BytesIO(image_source) if isinstance(image_source, bytes) else image_source
            stream.seek(0)
            data = stream.read()
            if len(data) == 0:
                return False, "Empty byte stream received", metadata

            stream.seek(0)
            with Image.open(stream) as img:
                img.verify()

            stream.seek(0)
            with Image.open(stream) as img:
                metadata["format"] = img.format
                metadata["mode"] = img.mode
                metadata["width"], metadata["height"] = img.size
                if img.width <= 0 or img.height <= 0:
                    return False, "Invalid image dimensions (<= 0)", metadata
        else:
            return False, f"Unsupported source type: {type(image_source)}", metadata

        return True, None, metadata

    except Exception as exc:
        return False, f"Image validation failed: {str(exc)}", metadata


def load_and_preprocess_image(
    image_input: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
    apply_mobilenet_norm: bool = True,
) -> np.ndarray:
    """
    Load an image safely from multiple input modalities and preprocess for MobileNetV2.

    Preprocessing includes:
    1. Alpha-channel or grayscale safe conversion to 3-channel RGB.
    2. Resizing with anti-aliasing to target_size.
    3. MobileNetV2 scaling to [-1.0, 1.0].
    4. Batch dimension expansion (returns shape (1, H, W, 3)).

    Args:
        image_input: File path, bytes, BytesIO, PIL Image, or uint8 numpy array.
        target_size: (height, width) tuple, default (224, 224).
        apply_mobilenet_norm: If True, applies mobilenet_v2.preprocess_input [-1, 1].

    Returns:
        np.ndarray with shape (1, target_size[0], target_size[1], 3), dtype float32.
    """
    pil_img: Image.Image

    if isinstance(image_input, Image.Image):
        pil_img = image_input
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif image_input.ndim == 3:
            if image_input.shape[2] == 4:
                pil_img = Image.fromarray(image_input).convert("RGBA")
            elif image_input.shape[2] == 3:
                pil_img = Image.fromarray(image_input)
            elif image_input.shape[2] == 1:
                pil_img = Image.fromarray(image_input.squeeze(-1)).convert("RGB")
            else:
                raise ValueError(f"Unsupported channel depth: {image_input.shape[2]}")
        else:
            raise ValueError(f"Expected 2D or 3D array, got {image_input.ndim}D")
    elif isinstance(image_input, (str, Path)):
        is_valid, err, _ = validate_image_file(image_input)
        if not is_valid:
            raise ValueError(f"Invalid image file: {err}")
        pil_img = Image.open(image_input)
    elif isinstance(image_input, (bytes, io.BytesIO)):
        is_valid, err, _ = validate_image_file(image_input)
        if not is_valid:
            raise ValueError(f"Invalid image bytes: {err}")
        stream = io.BytesIO(image_input) if isinstance(image_input, bytes) else image_input
        stream.seek(0)
        pil_img = Image.open(stream)
    else:
        raise TypeError(f"Unsupported input type: {type(image_input)}")

    # Convert safely to RGB
    if pil_img.mode == "RGBA":
        # Alpha composite with pure white background to avoid transparent dark artifacts
        background = Image.new("RGB", pil_img.size, (255, 255, 255))
        background.paste(pil_img, mask=pil_img.split()[3])
        pil_img = background
    elif pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    # Resize with high quality resampling (Image.Resampling.BILINEAR or BICUBIC)
    if pil_img.size != (target_size[1], target_size[0]):
        pil_img = pil_img.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)

    arr = np.asarray(pil_img, dtype=np.float32)

    if apply_mobilenet_norm:
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)

    return np.expand_dims(arr, axis=0)


def load_display_image(
    image_input: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    max_size: Optional[Tuple[int, int]] = (600, 600)
) -> Image.Image:
    """
    Safely load an image into a PIL Image suitable for UI display.
    """
    if isinstance(image_input, Image.Image):
        img = image_input.copy()
    elif isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, (bytes, io.BytesIO)):
        stream = io.BytesIO(image_input) if isinstance(image_input, bytes) else image_input
        stream.seek(0)
        img = Image.open(stream)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input.astype(np.uint8))
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if max_size is not None:
        img.thumbnail(max_size, Image.Resampling.BILINEAR)

    return img


def get_data_augmentation_layers() -> tf.keras.Sequential:
    """
    Build data augmentation pipeline using native Keras layers.

    NOTE:
    - These transformations are only active during training (`training=True`).
    - During validation and testing (`training=False`), this layer performs an identity pass.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
    ], name="data_augmentation")


def find_last_conv_layer(model: tf.keras.Model) -> Optional[str]:
    """
    Locate the deepest convolutional or activation layer in the base model.
    """
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            sub_last = find_last_conv_layer(layer)
            if sub_last:
                return sub_last
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D, tf.keras.layers.ReLU)):
            return layer.name
    return None


def generate_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    last_conv_layer_name: Optional[str] = None,
    pred_index: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Compute Grad-CAM coarse localization heatmap.

    Args:
        model: Trained Keras defect classification model.
        img_array: Preprocessed input image batch of shape (1, H, W, 3).
        last_conv_layer_name: Optional target convolutional layer name.
        pred_index: Class index to compute gradients for (defaults to top prediction).

    Returns:
        2D numpy array with values in [0, 1] representing attribution heatmap,
        or None if gradient graph cannot be constructed.

    Disclaimer:
        Grad-CAM visualizes receptive field feature activations.
        It does NOT provide pixel-level ground truth anomaly segmentation.
    """
    try:
        # Check if model has a nested base model (e.g. MobileNetV2)
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break

        target_model = base_model if base_model is not None else model

        if last_conv_layer_name is None:
            # Typical MobileNetV2 final conv feature map layer
            for candidate in ["Conv_1", "out_relu", "Conv_1_bn"]:
                try:
                    target_model.get_layer(candidate)
                    last_conv_layer_name = candidate
                    break
                except ValueError:
                    continue

        if last_conv_layer_name is None:
            last_conv_layer_name = find_last_conv_layer(target_model)

        if last_conv_layer_name is None:
            return None

        # Build Grad-CAM gradient extractor
        grad_model = tf.keras.Model(
            inputs=[model.inputs],
            outputs=[target_model.get_layer(last_conv_layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array, training=False)
            if pred_index is None:
                if predictions.shape[-1] == 1:
                    loss = predictions[0][0]
                else:
                    pred_index = tf.argmax(predictions[0])
                    loss = predictions[:, pred_index]
            else:
                if predictions.shape[-1] == 1:
                    loss = predictions[0][0] if pred_index == 1 else (1.0 - predictions[0][0])
                else:
                    loss = predictions[:, pred_index]

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU to focus only on features that have a positive influence on the target class
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        return heatmap.numpy()

    except Exception:
        return None


def overlay_heatmap_on_image(
    heatmap: np.ndarray,
    original_image: Union[Image.Image, np.ndarray],
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET
) -> Image.Image:
    """
    Overlay a Grad-CAM heatmap onto the original image.

    Args:
        heatmap: 2D float array in [0, 1].
        original_image: PIL Image or RGB uint8 array.
        alpha: Heatmap transparency factor (0.0 = original image only, 1.0 = heatmap only).
        colormap: OpenCV colormap (default COLORMAP_JET).

    Returns:
        Blended PIL Image in RGB format.
    """
    if isinstance(original_image, Image.Image):
        orig_np = np.array(original_image.convert("RGB"))
    else:
        orig_np = original_image.copy()

    h, w = orig_np.shape[:2]
    # Resize heatmap to match original image dimensions
    resized_heatmap = cv2.resize(heatmap, (w, h))
    uint8_heatmap = np.uint8(255 * np.clip(resized_heatmap, 0, 1))

    # Apply colormap
    colored_heatmap = cv2.applyColorMap(uint8_heatmap, colormap)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    blended = cv2.addWeighted(orig_np, 1.0 - alpha, colored_heatmap, alpha, 0)
    return Image.fromarray(blended)
