import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/images/val")
    parser.add_argument("--model", default="artifacts/defect_classifier.keras")
    args = parser.parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit("Model not found. Run train.py first.")
    ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir, image_size=(224, 224), batch_size=32, shuffle=False,
        label_mode="binary", class_names=["defect", "good"]
    )
    y_true = np.concatenate([y.numpy().reshape(-1) for _, y in ds]).astype(int)
    model = tf.keras.models.load_model(model_path)
    probs = model.predict(ds, verbose=0).reshape(-1)
    y_pred = (probs >= 0.5).astype(int)
    print("Class order: defect=0, good=1")
    print(classification_report(y_true, y_pred, target_names=["defect", "good"], zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    print("Review defect false negatives specifically. A high overall accuracy can hide unsafe misses.")

if __name__ == "__main__":
    main()
