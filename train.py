"""
Industrial Defect Detection - Transfer Learning Training Pipeline.

Features:
- MobileNetV2 backbone with ImageNet pretrained weights and robust offline fallback.
- Strictly isolated data pipelines: data augmentation applied exclusively to training data.
- Dynamic support for both binary (good vs defective) and multi-class classification.
- Callbacks for EarlyStopping, ModelCheckpoint, and Learning Rate decay.
- Saves model weights, class label mappings, configuration metadata, and training history.
- Built-in data leakage safeguards.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import tensorflow as tf

from preprocessing import get_data_augmentation_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 Industrial Defect Detection Model.")
    parser.add_argument("--data_dir", default="data/images", help="Root data directory containing train/ and val/")
    parser.add_argument("--train_dir", default=None, help="Explicit training directory (overrides data_dir/train)")
    parser.add_argument("--val_dir", default=None, help="Explicit validation directory (overrides data_dir/val)")
    parser.add_argument("--output_model", default="artifacts/defect_classifier.keras", help="Path to save trained Keras model")
    parser.add_argument("--output_labels", default="artifacts/class_labels.json", help="Path to save class label mappings")
    parser.add_argument("--output_config", default="artifacts/config.json", help="Path to save training config and metadata")
    parser.add_argument("--output_history", default="artifacts/training_history.json", help="Path to save training history")
    parser.add_argument("--epochs", type=int, default=10, help="Initial training epochs")
    parser.add_argument("--fine_tune_epochs", type=int, default=0, help="Optional fine-tuning epochs with unfrozen top layers")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5, help="Fine-tuning learning rate")
    parser.add_argument("--img_size", type=int, default=224, help="Image resolution (width and height)")
    parser.add_argument("--weights", default="imagenet", choices=["imagenet", "none"], help="Pretrained weights")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def validate_directories(train_dir: Path, val_dir: Path) -> List[str]:
    """
    Validate that training and validation directories exist and contain identical class subfolders.
    """
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    train_classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    val_classes = sorted([d.name for d in val_dir.iterdir() if d.is_dir()])

    if len(train_classes) < 2:
        raise ValueError(
            f"Training directory '{train_dir}' must contain at least 2 class subdirectories (e.g. 'defect' and 'good'). "
            f"Found: {train_classes}"
        )

    if train_classes != val_classes:
        raise ValueError(
            f"Class subfolder mismatch between train and val:\n"
            f"  Train classes: {train_classes}\n"
            f"  Val classes:   {val_classes}"
        )

    # Check for empty directories
    for cls in train_classes:
        train_count = len(list((train_dir / cls).glob("*")))
        val_count = len(list((val_dir / cls).glob("*")))
        if train_count == 0:
            raise ValueError(f"Train class folder '{cls}' has 0 images.")
        if val_count == 0:
            raise ValueError(f"Val class folder '{cls}' has 0 images.")

    return train_classes


def build_model(
    img_size: int,
    num_classes: int,
    is_binary: bool,
    weights_choice: str = "imagenet",
    learning_rate: float = 1e-3
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Construct transfer-learning model based on MobileNetV2.

    Returns:
        (full_model, base_model)
    """
    input_shape = (img_size, img_size, 3)
    weights_to_load = "imagenet" if weights_choice == "imagenet" else None

    # Load MobileNetV2 with fallback in case weights are offline/unavailable
    base_model = None
    if weights_to_load == "imagenet":
        try:
            base_model = tf.keras.applications.MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights="imagenet"
            )
            print("[INFO] Successfully loaded MobileNetV2 with ImageNet pretrained weights.")
        except Exception as exc:
            print(f"[WARNING] Could not load ImageNet weights ({exc}). Falling back to random initialization.")
            weights_to_load = None

    if base_model is None:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None
        )
        print("[INFO] Initialized MobileNetV2 with random weights (no pretrained weights).")

    # Freeze base model for feature extraction
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    # Base model forward pass (training=False keeps BatchNormalization layers in inference mode)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="head_dense_1")(x)
    x = tf.keras.layers.Dropout(0.2, name="head_dropout_2")(x)

    if is_binary:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="classification_output")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="IndustrialDefectDetectorBinary")
        metrics = [
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ]
        loss_fn = "binary_crossentropy"
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classification_output")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="IndustrialDefectDetectorMultiClass")
        metrics = [
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        ]
        loss_fn = "sparse_categorical_crossentropy"

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
    return model, base_model


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    # Resolve train and val directories
    root_data = Path(args.data_dir)
    train_dir = Path(args.train_dir) if args.train_dir else root_data / "train"
    val_dir = Path(args.val_dir) if args.val_dir else root_data / "val"

    print("================================================================")
    print(" Industrial Defect Detection System - Training Pipeline")
    print("================================================================")
    print(f" Train directory: {train_dir}")
    print(f" Val directory:   {val_dir}")

    # Validate directory structure and discover classes
    class_names = validate_directories(train_dir, val_dir)
    num_classes = len(class_names)
    is_binary = (num_classes == 2)
    label_mode = "binary" if is_binary else "int"

    print(f" Discovered classes ({num_classes}): {class_names}")
    print(f" Classification task: {'Binary (Defect vs Good)' if is_binary else 'Multi-Class'}")

    img_size = (args.img_size, args.img_size)

    # Load raw datasets from directories
    train_raw_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=args.batch_size,
        label_mode=label_mode,
        class_names=class_names,
        shuffle=True,
        seed=args.seed
    )

    val_raw_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=args.batch_size,
        label_mode=label_mode,
        class_names=class_names,
        shuffle=False
    )

    # Strict isolation: Augmentation is applied ONLY to training data
    augmentation_layers = get_data_augmentation_layers()

    def train_preprocess(images, labels):
        # Augment
        augmented = augmentation_layers(images, training=True)
        # MobileNetV2 normalizes [0, 255] to [-1.0, 1.0]
        preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(augmented)
        return preprocessed, labels

    def val_preprocess(images, labels):
        # Validation strictly applies NO augmentation
        preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        return preprocessed, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw_ds.map(train_preprocess, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_raw_ds.map(val_preprocess, num_parallel_calls=autotune).prefetch(autotune)

    # Build model
    model, base_model = build_model(
        img_size=args.img_size,
        num_classes=num_classes,
        is_binary=is_binary,
        weights_choice=args.weights,
        learning_rate=args.learning_rate
    )

    output_model_path = Path(args.output_model)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print(f"\n[PHASE 1] Training classification head ({args.epochs} epochs)...")
    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    full_history = {k: [float(v) for v in vals] for k, vals in history_phase1.history.items()}

    # Phase 2: Optional Fine-Tuning of top MobileNetV2 layers
    if args.fine_tune_epochs > 0:
        print(f"\n[PHASE 2] Fine-tuning top base layers ({args.fine_tune_epochs} epochs at lr={args.fine_tune_lr})...")
        base_model.trainable = True
        # Fine-tune only layers starting from index 100 onwards
        fine_tune_at = 100
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

        if is_binary:
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
                loss="binary_crossentropy",
                metrics=[
                    tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                    tf.keras.metrics.Precision(name="precision"),
                    tf.keras.metrics.Recall(name="recall"),
                    tf.keras.metrics.AUC(name="auc"),
                ]
            )
        else:
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
                loss="sparse_categorical_crossentropy",
                metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
            )

        history_phase2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs + args.fine_tune_epochs,
            initial_epoch=len(history_phase1.epoch),
            callbacks=callbacks
        )

        for k, vals in history_phase2.history.items():
            if k in full_history:
                full_history[k].extend([float(v) for v in vals])
            else:
                full_history[k] = [float(v) for v in vals]

    # Save final model explicitly if checkpoint didn't trigger on last step
    model.save(str(output_model_path))
    print(f"\n[INFO] Model saved successfully to: {output_model_path}")

    # Save class label mappings
    class_labels_meta = {
        "classes": class_names,
        "class_to_idx": {cls: idx for idx, cls in enumerate(class_names)},
        "idx_to_class": {idx: cls for idx, cls in enumerate(class_names)},
        "is_binary": is_binary,
        "input_shape": [args.img_size, args.img_size, 3],
        "default_threshold": 0.5,
        "model_file": str(output_model_path.name)
    }
    output_labels_path = Path(args.output_labels)
    output_labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_labels_path, "w") as f:
        json.dump(class_labels_meta, f, indent=2)
    print(f"[INFO] Class labels mapping saved to: {output_labels_path}")

    # Save training configuration
    config_meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "architecture": "MobileNetV2",
        "weights": args.weights,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "initial_epochs": args.epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "initial_learning_rate": args.learning_rate,
        "fine_tune_learning_rate": args.fine_tune_lr,
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "classes": class_names,
        "is_binary": is_binary,
        "data_leakage_safeguards": "Splits isolated; augmentation applied exclusively to train_ds; validation preprocessed without transforms"
    }
    output_config_path = Path(args.output_config)
    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_config_path, "w") as f:
        json.dump(config_meta, f, indent=2)
    print(f"[INFO] Training configuration saved to: {output_config_path}")

    # Save training history
    output_history_path = Path(args.output_history)
    output_history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_history_path, "w") as f:
        json.dump(full_history, f, indent=2)
    print(f"[INFO] Training history saved to: {output_history_path}")

    # Print summary of final epoch
    final_val_acc = full_history.get("val_accuracy", [0])[-1]
    final_val_loss = full_history.get("val_loss", [0])[-1]
    print("----------------------------------------------------------------")
    print(f" Training Complete.")
    print(f" Final Validation Loss:     {final_val_loss:.4f}")
    print(f" Final Validation Accuracy: {final_val_acc * 100:.2f}%")
    if is_binary and "val_precision" in full_history:
        print(f" Final Validation Precision: {full_history['val_precision'][-1]:.4f}")
        print(f" Final Validation Recall:    {full_history['val_recall'][-1]:.4f}")
    print("----------------------------------------------------------------")
    print(" Reliability Notice: Validation metrics measure validation split performance.")
    print(" Always evaluate on an independent test split before operational deployment.")


if __name__ == "__main__":
    main()
