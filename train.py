import argparse
from pathlib import Path
import tensorflow as tf

def main():
    parser = argparse.ArgumentParser(description="Train a binary image classifier from directory-organized images.")
    parser.add_argument("--data_dir", default="data/images", help="Directory containing train/ and val/ folders")
    parser.add_argument("--output", default="artifacts/defect_classifier.keras")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    root = Path(args.data_dir)
    train_dir, val_dir = root / "train", root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise SystemExit(
            "Expected folders: data/images/train/{defect,good} and data/images/val/{defect,good}. "
            "Add a properly labelled dataset first."
        )

    img_size = (224, 224)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=img_size, batch_size=32, label_mode="binary",
        class_names=["defect", "good"], seed=42
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=img_size, batch_size=32, label_mode="binary",
        class_names=["defect", "good"], shuffle=False
    )
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=img_size + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=img_size + (3,))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall"),
                           tf.keras.metrics.AUC(name="auc")])

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.output, monitor="val_loss", save_best_only=True)
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    print("Class order:", train_ds.class_names if hasattr(train_ds, "class_names") else ["defect", "good"])
    print(f"Saved model to {args.output}")

if __name__ == "__main__":
    main()
