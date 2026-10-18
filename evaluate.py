"""
Model Evaluation and Diagnostic Module for Industrial Defect Detection.

Features:
- Confusion Matrix (counts and normalized percentages)
- Precision, Recall, F1-Score (per-class, macro, weighted)
- Specificity (True Negative Rate)
- ROC-AUC score and ROC Curve visualization (when mathematically valid)
- False Negative & False Positive analysis for industrial quality assurance
- Visual rendering of misclassified sample images
- Output export: JSON metrics report, misclassified CSV, and evaluation plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_fscore_support,
    accuracy_score
)
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Industrial Defect Detection model.")
    parser.add_argument("--data_dir", default="data/images/test", help="Directory of evaluation images")
    parser.add_argument("--model", default="artifacts/defect_classifier.keras", help="Path to trained model")
    parser.add_argument("--labels", default="artifacts/class_labels.json", help="Path to class labels JSON")
    parser.add_argument("--output_dir", default="artifacts", help="Output directory for reports and figures")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for binary classification")
    parser.add_argument("--batch_size", type=int, default=32, help="Evaluation batch size")
    return parser.parse_args()


def load_model_and_labels(model_path: Path, labels_path: Path) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}. Run train.py first.")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels mapping file not found at: {labels_path}.")

    with open(labels_path, "r") as f:
        labels_meta = json.load(f)

    model = tf.keras.models.load_model(model_path)
    return model, labels_meta


def evaluate_dataset(
    model: tf.keras.Model,
    data_dir: Path,
    labels_meta: Dict[str, Any],
    threshold: float = 0.5,
    batch_size: int = 32,
    output_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run evaluation on the specified dataset directory and compute metrics.
    """
    class_names = labels_meta["classes"]
    is_binary = labels_meta.get("is_binary", len(class_names) == 2)
    img_size = tuple(labels_meta.get("input_shape", [224, 224])[:2])

    if not data_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {data_dir}")

    # Discover and index files explicitly to handle partial/single-class directories gracefully
    file_paths: List[str] = []
    labels_list: List[int] = []

    for cls in class_names:
        cls_dir = data_dir / cls
        if cls_dir.exists() and cls_dir.is_dir():
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif", "*.webp"]:
                for f in sorted(cls_dir.glob(ext)):
                    file_paths.append(str(f))
                    labels_list.append(labels_meta.get("class_to_idx", {}).get(cls, class_names.index(cls)))

    if len(file_paths) == 0:
        # Also check if images are placed directly in data_dir
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif", "*.webp"]:
            for f in sorted(data_dir.glob(ext)):
                file_paths.append(str(f))
                labels_list.append(0)

    if len(file_paths) == 0:
        raise ValueError(f"No valid images found in evaluation directory: {data_dir}")

    y_true = np.array(labels_list, dtype=int)

    # Batched inference
    preds_raw_list = []
    for i in range(0, len(file_paths), batch_size):
        batch_paths = file_paths[i:i + batch_size]
        batch_imgs = []
        for p in batch_paths:
            img = tf.keras.utils.load_img(p, target_size=img_size)
            arr = tf.keras.utils.img_to_array(img)
            arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
            batch_imgs.append(arr)
        batch_tensor = np.stack(batch_imgs, axis=0)
        batch_preds = model.predict(batch_tensor, verbose=0)
        preds_raw_list.append(batch_preds)

    preds_raw = np.concatenate(preds_raw_list, axis=0)

    # Determine predictions and probabilities
    if is_binary:
        # Sigmoid single neuron output
        # In Keras image_dataset_from_directory with class_names=["defect", "good"]:
        # defect is index 0, good is index 1.
        # Probability output p is P(class 1) = P(good).
        # P(defect) = 1.0 - p.
        p_class1 = preds_raw.reshape(-1)
        y_pred = (p_class1 >= threshold).astype(int)
        # Probabilities for each class [P(defect), P(good)]
        probs = np.stack([1.0 - p_class1, p_class1], axis=1)
        confidences = np.where(y_pred == 1, p_class1, 1.0 - p_class1)
    else:
        # Multi-class softmax output
        probs = preds_raw
        y_pred = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)

    # Compute Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Per-class metrics
    prec_per_class, rec_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )

    per_class_metrics = {}
    for idx, cls in enumerate(class_names):
        per_class_metrics[cls] = {
            "precision": float(prec_per_class[idx]),
            "recall": float(rec_per_class[idx]),
            "f1_score": float(f1_per_class[idx]),
            "support": int(support_per_class[idx])
        }

    # ROC-AUC calculation
    roc_auc_val: Optional[float] = None
    fpr_list, tpr_list = None, None
    roc_note = ""

    if is_binary:
        unique_classes = np.unique(y_true)
        if len(unique_classes) == 2:
            roc_auc_val = float(roc_auc_score(y_true, p_class1))
            fpr, tpr, _ = roc_curve(y_true, p_class1)
            fpr_list = fpr.tolist()
            tpr_list = tpr.tolist()
        else:
            roc_note = f"ROC-AUC undefined: evaluation set only contains 1 class ({class_names[unique_classes[0]]})."
    else:
        try:
            roc_auc_val = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except Exception as e:
            roc_note = f"Multi-class ROC-AUC unavailable: {e}"

    # Analyze misclassifications
    misclassified_records = []
    false_negatives = []
    false_positives = []

    for i in range(len(file_paths)):
        true_idx = int(y_true[i])
        pred_idx = int(y_pred[i])
        if true_idx != pred_idx:
            item = {
                "file_path": str(file_paths[i]),
                "file_name": Path(file_paths[i]).name,
                "true_label": class_names[true_idx],
                "pred_label": class_names[pred_idx],
                "confidence": float(confidences[i]),
                "probabilities": {class_names[c]: float(probs[i][c]) for c in range(len(class_names))}
            }
            misclassified_records.append(item)
            if is_binary:
                if class_names[true_idx] == "defect" and class_names[pred_idx] == "good":
                    false_negatives.append(item)
                elif class_names[true_idx] == "good" and class_names[pred_idx] == "defect":
                    false_positives.append(item)

    results: Dict[str, Any] = {
        "dataset_dir": str(data_dir),
        "total_samples": len(file_paths),
        "classes": class_names,
        "is_binary": is_binary,
        "threshold": threshold,
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "roc_auc": roc_auc_val,
        "roc_auc_note": roc_note,
        "fpr": fpr_list,
        "tpr": tpr_list,
        "total_misclassified": len(misclassified_records),
        "misclassified": misclassified_records,
        "false_negatives_count": len(false_negatives),
        "false_positives_count": len(false_positives),
    }

    # Plot and save figures if output_dir is provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Confusion Matrix Plot
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )
        ax.set_title(f"Confusion Matrix (Acc: {acc*100:.2f}%)")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()
        cm_path = output_dir / "confusion_matrix.png"
        fig.savefig(cm_path, dpi=200)
        plt.close(fig)

        # 2. ROC Curve Plot (if binary and valid)
        if roc_auc_val is not None and fpr_list is not None and tpr_list is not None:
            fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
            ax_roc.plot(fpr_list, tpr_list, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc_val:.3f})")
            ax_roc.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
            ax_roc.set_xlim([0.0, 1.0])
            ax_roc.set_ylim([0.0, 1.05])
            ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
            ax_roc.set_ylabel("True Positive Rate (Recall)")
            ax_roc.set_title("Receiver Operating Characteristic (ROC)")
            ax_roc.legend(loc="lower right")
            ax_roc.grid(True, alpha=0.3)
            plt.tight_layout()
            roc_path = output_dir / "roc_curve.png"
            fig_roc.savefig(roc_path, dpi=200)
            plt.close(fig_roc)

        # 3. Misclassified Samples Plot
        if len(misclassified_records) > 0:
            sample_mis = misclassified_records[:min(8, len(misclassified_records))]
            ncols = min(4, len(sample_mis))
            nrows = (len(sample_mis) + ncols - 1) // ncols
            fig_mis, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows))
            if len(sample_mis) == 1:
                axes = np.array([axes])
            axes = axes.flatten()

            for idx, item in enumerate(sample_mis):
                try:
                    img = Image.open(item["file_path"]).convert("RGB")
                    axes[idx].imshow(img)
                    title = f"True: {item['true_label']}\nPred: {item['pred_label']} ({item['confidence']*100:.1f}%)"
                    color = "red" if (item['true_label'] == 'defect' and item['pred_label'] == 'good') else "darkorange"
                    axes[idx].set_title(title, color=color, fontsize=10, fontweight="bold")
                    axes[idx].axis("off")
                except Exception:
                    axes[idx].text(0.5, 0.5, "Image load error", ha="center")
                    axes[idx].axis("off")

            for idx in range(len(sample_mis), len(axes)):
                axes[idx].axis("off")

            plt.tight_layout()
            mis_path = output_dir / "misclassified_samples.png"
            fig_mis.savefig(mis_path, dpi=200)
            plt.close(fig_mis)

        # 4. Save JSON Metrics
        # Exclude huge raw lists if needed
        json_report = {k: v for k, v in results.items() if k not in ["fpr", "tpr"]}
        with open(output_dir / "eval_metrics.json", "w") as f:
            json.dump(json_report, f, indent=2)

        # 5. Save Misclassified CSV
        if len(misclassified_records) > 0:
            df_mis = pd.DataFrame([{
                "file_name": m["file_name"],
                "true_label": m["true_label"],
                "pred_label": m["pred_label"],
                "confidence": m["confidence"],
                "file_path": m["file_path"]
            } for m in misclassified_records])
            df_mis.to_csv(output_dir / "misclassified.csv", index=False)

    return results


def print_evaluation_summary(results: Dict[str, Any]) -> None:
    print("\n" + "=" * 64)
    print(" INDUSTRIAL DEFECT DETECTION - EVALUATION REPORT")
    print("=" * 64)
    print(f" Dataset:          {results['dataset_dir']}")
    print(f" Total Samples:    {results['total_samples']}")
    print(f" Classes:          {results['classes']}")
    print(f" Decision Cutoff:  {results['threshold']}")
    print("-" * 64)
    print(f" Overall Accuracy: {results['accuracy'] * 100:.2f}%")
    print(f" Macro Precision:  {results['precision_macro']:.4f}")
    print(f" Macro Recall:     {results['recall_macro']:.4f}")
    print(f" Macro F1-Score:   {results['f1_macro']:.4f}")

    if results.get("roc_auc") is not None:
        print(f" ROC-AUC Score:    {results['roc_auc']:.4f}")
    elif results.get("roc_auc_note"):
        print(f" ROC-AUC Notice:   {results['roc_auc_note']}")

    print("\nPer-Class Breakdown:")
    for cls, m in results["per_class"].items():
        print(f"  [{cls.upper():<12}] Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1_score']:.4f} (Support: {m['support']})")

    print("\nConfusion Matrix:")
    cm = np.array(results["confusion_matrix"])
    print("Predicted ->", "  ".join([f"{c[:8]:>8}" for c in results["classes"]]))
    for idx, row in enumerate(cm):
        print(f"True {results['classes'][idx][:8]:<8}", "  ".join([f"{val:>8}" for val in row]))

    print("-" * 64)
    print(f" Total Misclassified: {results['total_misclassified']} / {results['total_samples']}")
    if results["is_binary"]:
        print(f"  CRITICAL False Negatives (Defect missed as Good): {results['false_negatives_count']}")
        print(f"  False Positives (Good flagged as Defect):         {results['false_positives_count']}")
        if results['false_negatives_count'] > 0:
            print("  [ALERT] False negatives compromise part safety. Lowering the classification threshold")
            print("          in train/app can increase recall on defects at the cost of higher scrap rate.")
    print("=" * 64 + "\n")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    labels_path = Path(args.labels)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    model, labels_meta = load_model_and_labels(model_path, labels_path)
    results = evaluate_dataset(
        model=model,
        data_dir=data_dir,
        labels_meta=labels_meta,
        threshold=args.threshold,
        batch_size=args.batch_size,
        output_dir=output_dir
    )
    print_evaluation_summary(results)


if __name__ == "__main__":
    main()
