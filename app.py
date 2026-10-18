"""
Streamlit Web Dashboard for Industrial Defect Detection System.

Features:
- Single image upload & inspection with format validation and confidence scoring
- Batch image upload, processing, summary KPIs, and CSV export
- Model evaluation explorer: Confusion Matrix, Classification Report, ROC-AUC, Misclassifications
- Explainability: Grad-CAM coarse feature attention heatmap overlay
- Documented dataset architecture, data leakage precautions, and industrial limitations
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
import streamlit as st
import tensorflow as tf

from preprocessing import (
    validate_image_file,
    load_and_preprocess_image,
    load_display_image,
    generate_gradcam_heatmap,
    overlay_heatmap_on_image,
    SUPPORTED_EXTENSIONS
)

# Page configuration
st.set_page_config(
    page_title="Industrial Defect Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for industrial QA engineering aesthetics
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #005596;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        margin-bottom: 12px;
    }
    .badge-defect {
        background-color: #ffebee;
        color: #c62828;
        font-weight: bold;
        padding: 6px 12px;
        border-radius: 6px;
        border: 1px solid #ef9a9a;
        display: inline-block;
    }
    .badge-good {
        background-color: #e8f5e9;
        color: #2e7d32;
        font-weight: bold;
        padding: 6px 12px;
        border-radius: 6px;
        border: 1px solid #a5d6a7;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path("artifacts/defect_classifier.keras")
LABELS_PATH = Path("artifacts/class_labels.json")
EVAL_METRICS_PATH = Path("artifacts/eval_metrics.json")
HISTORY_PATH = Path("artifacts/training_history.json")


@st.cache_resource
def load_cached_model(model_path_str: str) -> Optional[tf.keras.Model]:
    p = Path(model_path_str)
    if not p.exists():
        return None
    try:
        return tf.keras.models.load_model(p)
    except Exception as exc:
        st.error(f"Failed to load model from {p}: {exc}")
        return None


def load_labels_metadata() -> Dict[str, Any]:
    if LABELS_PATH.exists():
        try:
            with open(LABELS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "classes": ["defect", "good"],
        "class_to_idx": {"defect": 0, "good": 1},
        "idx_to_class": {"0": "defect", "1": "good"},
        "is_binary": True,
        "input_shape": [224, 224, 3],
        "default_threshold": 0.5
    }


def predict_single_array(
    model: tf.keras.Model,
    img_batch: np.ndarray,
    labels_meta: Dict[str, Any],
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Run prediction on preprocessed image batch of shape (1, H, W, 3).
    """
    class_names = labels_meta["classes"]
    is_binary = labels_meta.get("is_binary", len(class_names) == 2)

    raw_pred = model.predict(img_batch, verbose=0)

    if is_binary:
        # In Keras image_dataset_from_directory with ["defect", "good"]:
        # defect is index 0, good is index 1.
        # Probability raw_pred[0][0] is P(class 1) = P(good).
        p_good = float(raw_pred[0][0])
        p_defect = 1.0 - p_good

        # Prediction decision against custom threshold:
        # If P(good) >= threshold, classify as good; else classify as defect.
        pred_idx = 1 if p_good >= threshold else 0
        pred_class = class_names[pred_idx]
        confidence = p_good if pred_idx == 1 else p_defect
        probabilities = {
            class_names[0]: p_defect,
            class_names[1]: p_good
        }
    else:
        probs = raw_pred[0]
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = float(probs[pred_idx])
        probabilities = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    return {
        "pred_class": pred_class,
        "pred_index": pred_idx,
        "confidence": confidence,
        "probabilities": probabilities,
        "is_binary": is_binary,
        "raw_prediction": raw_pred
    }


# ==============================================================
# SIDEBAR
# ==============================================================
st.sidebar.title("Industrial CV Inspection")
st.sidebar.caption("Computer Vision Quality Assurance System")

model = load_cached_model(str(MODEL_PATH))
labels_meta = load_labels_metadata()
class_names = labels_meta["classes"]
is_binary = labels_meta.get("is_binary", len(class_names) == 2)

st.sidebar.markdown("### System Status")
if model is not None:
    st.sidebar.success(f"Model Active: `{MODEL_PATH.name}`")
    st.sidebar.markdown(f"**Task Type:** {'Binary Defect Detection' if is_binary else 'Multi-Class Defect Classification'}")
    st.sidebar.markdown(f"**Target Classes:** `{', '.join(class_names)}`")
else:
    st.sidebar.warning("No trained model loaded.")
    st.sidebar.info("Train a model using `python train.py` to activate live inference.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Decision Parameters")
threshold = st.sidebar.slider(
    "Defect Decision Threshold (Good Cutoff)",
    min_value=0.05,
    max_value=0.95,
    value=float(labels_meta.get("default_threshold", 0.5)),
    step=0.05,
    help="Cutoff for classifying as Good. Lower values prioritize safety by flagging more suspected defects (minimizing False Negatives)."
)
st.sidebar.caption("Tip: In manufacturing quality control, lowering threshold catches subtle defects at the cost of higher scrap rates.")

# Navigation
st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Select Workflow View:",
    [
        "Single Image Inspection",
        "Batch Inspection & CSV Export",
        "Model Evaluation & Diagnostics",
        "Explainability & Grad-CAM Heatmap",
        "Dataset Architecture & Reliability Guidelines"
    ]
)

# Header
st.title("Industrial Defect Detection System")
st.caption("Powered by MobileNetV2 Transfer Learning | Quality Inspection & Defect Classification")


# ==============================================================
# PAGE 1: SINGLE IMAGE INSPECTION
# ==============================================================
if page == "Single Image Inspection":
    st.header("Single Part Inspection")
    st.markdown("Upload a manufactured part image to detect surface defects and examine prediction confidence.")

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Upload Part Image",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
            help="Supported formats: JPEG, PNG, BMP, TIFF, WebP"
        )

        sample_choice = st.selectbox(
            "Or select a sample from existing dataset / samples:",
            ["(None - Use Uploaded File)"] + [
                str(p.as_posix()) for p in sorted(Path("archive/NEU-DET").glob("**/*.jpg"))[:6]
            ] + [
                str(p.as_posix()) for p in sorted(Path("data").glob("**/*.png"))[:6]
            ]
        )

    image_source = None
    if uploaded_file is not None:
        image_source = uploaded_file.getvalue()
    elif sample_choice != "(None - Use Uploaded File)":
        image_source = sample_choice

    if image_source is not None:
        # Validate image format safely
        is_valid, err_msg, metadata = validate_image_file(image_source)

        if not is_valid:
            st.error(f"Image Format Validation Failed: {err_msg}")
        else:
            with col1:
                st.success(f"Image Validated: {metadata.get('format', 'Image')} ({metadata.get('width')}x{metadata.get('height')} px)")
                display_img = load_display_image(image_source)
                st.image(display_img, caption="Input Part Inspection Image", width="stretch")

            with col2:
                st.subheader("Inspection Result")
                if model is None:
                    st.warning("Model not found. Please train a model first using `train.py`.")
                    st.code("python train.py --data_dir data/sample_dataset --epochs 5")
                else:
                    target_size = tuple(labels_meta.get("input_shape", [224, 224])[:2])
                    img_batch = load_and_preprocess_image(image_source, target_size=target_size)
                    result = predict_single_array(model, img_batch, labels_meta, threshold=threshold)

                    pred_class = result["pred_class"]
                    conf = result["confidence"]
                    probs = result["probabilities"]

                    is_defect = (pred_class == "defect" or (not is_binary and pred_class != "good"))

                    if is_defect:
                        st.markdown(f"<div class='badge-defect'>⚠️ DEFECT DETECTED: {pred_class.upper()}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='badge-good'>✅ NOMINAL PART: {pred_class.upper()}</div>", unsafe_allow_html=True)

                    st.markdown(f"**Confidence Score:** `{conf * 100:.2f}%`")
                    st.markdown(f"**Decision Threshold Applied:** `{threshold:.2f}`")

                    # Probabilities bar chart
                    st.markdown("#### Class Probabilities")
                    prob_df = pd.DataFrame({
                        "Class": list(probs.keys()),
                        "Probability": list(probs.values())
                    })
                    st.bar_chart(prob_df.set_index("Class"))

                    # Quick Grad-CAM preview
                    with st.expander("🔍 Quick Visual Saliency (Grad-CAM Heatmap)"):
                        st.caption("Coarse feature attribution showing regions influencing this prediction.")
                        heatmap = generate_gradcam_heatmap(model, img_batch, pred_index=result["pred_index"])
                        if heatmap is not None:
                            cam_overlay = overlay_heatmap_on_image(heatmap, display_img, alpha=0.45)
                            st.image(cam_overlay, caption="Grad-CAM Coarse Attribution Heatmap", width="stretch")
                        else:
                            st.info("Grad-CAM visualization not available for this layer structure.")


# ==============================================================
# PAGE 2: BATCH INSPECTION & CSV EXPORT
# ==============================================================
elif page == "Batch Inspection & CSV Export":
    st.header("Batch Industrial Part Inspection")
    st.markdown("Inspect multiple manufacturing images simultaneously, view aggregate quality KPIs, and export audit reports to CSV.")

    uploaded_files = st.file_uploader(
        "Upload Multiple Part Images",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        accept_multiple_files=True,
        help="Select multiple files or drag and drop an inspection batch."
    )

    if uploaded_files and len(uploaded_files) > 0:
        if model is None:
            st.error("Model not loaded. Train a model first to run batch inspection.")
        else:
            st.info(f"Processing batch of {len(uploaded_files)} images...")
            progress_bar = st.progress(0)

            records: List[Dict[str, Any]] = []
            target_size = tuple(labels_meta.get("input_shape", [224, 224])[:2])

            for idx, uf in enumerate(uploaded_files):
                data_bytes = uf.getvalue()
                is_valid, err_msg, meta = validate_image_file(data_bytes)

                if not is_valid:
                    records.append({
                        "filename": uf.name,
                        "status": "VALIDATION_FAILED",
                        "predicted_class": "ERROR",
                        "confidence": 0.0,
                        "notes": err_msg
                    })
                else:
                    try:
                        img_batch = load_and_preprocess_image(data_bytes, target_size=target_size)
                        pred = predict_single_array(model, img_batch, labels_meta, threshold=threshold)
                        records.append({
                            "filename": uf.name,
                            "status": "PROCESSED",
                            "predicted_class": pred["pred_class"],
                            "confidence": round(pred["confidence"] * 100, 2),
                            "notes": f"P(defect)={pred['probabilities'].get('defect', 0.0):.3f}"
                        })
                    except Exception as e:
                        records.append({
                            "filename": uf.name,
                            "status": "PREDICTION_ERROR",
                            "predicted_class": "ERROR",
                            "confidence": 0.0,
                            "notes": str(e)
                        })

                progress_bar.progress((idx + 1) / len(uploaded_files))

            df_batch = pd.DataFrame(records)

            # Aggregate KPIs
            st.markdown("### Batch Quality Metrics")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)

            total_valid = len(df_batch[df_batch["status"] == "PROCESSED"])
            defect_count = len(df_batch[(df_batch["status"] == "PROCESSED") & (df_batch["predicted_class"] != "good")])
            good_count = total_valid - defect_count
            defect_rate = (defect_count / total_valid * 100) if total_valid > 0 else 0.0

            with kpi1:
                st.metric("Total Scanned", len(df_batch))
            with kpi2:
                st.metric("Nominal Parts (Good)", good_count)
            with kpi3:
                st.metric("Defects Flagged", defect_count, delta=f"{defect_rate:.1f}% defect rate", delta_color="inverse")
            with kpi4:
                avg_conf = df_batch[df_batch["status"] == "PROCESSED"]["confidence"].mean() if total_valid > 0 else 0.0
                st.metric("Avg Confidence", f"{avg_conf:.1f}%")

            # Filter options
            st.markdown("### Inspection Table")
            filter_mode = st.selectbox("Filter inspection results:", ["All Items", "Defects Only", "Nominal (Good) Only", "Validation Errors"])
            if filter_mode == "Defects Only":
                displayed_df = df_batch[(df_batch["status"] == "PROCESSED") & (df_batch["predicted_class"] != "good")]
            elif filter_mode == "Nominal (Good) Only":
                displayed_df = df_batch[(df_batch["status"] == "PROCESSED") & (df_batch["predicted_class"] == "good")]
            elif filter_mode == "Validation Errors":
                displayed_df = df_batch[df_batch["status"] != "PROCESSED"]
            else:
                displayed_df = df_batch

            st.dataframe(displayed_df, width="stretch")

            # CSV Download
            csv_data = df_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Batch Results as CSV",
                data=csv_data,
                file_name="industrial_defect_inspection_results.csv",
                mime="text/csv"
            )
    else:
        st.info("Upload one or more images above to execute batch defect inspection.")


# ==============================================================
# PAGE 3: MODEL EVALUATION & DIAGNOSTICS
# ==============================================================
elif page == "Model Evaluation & Diagnostics":
    st.header("Model Evaluation & Diagnostics")
    st.markdown("Detailed quantitative verification: Confusion Matrix, Classification Report, Precision, Recall, F1-Score, and ROC-AUC.")

    # Check for precomputed evaluation results
    has_eval_metrics = EVAL_METRICS_PATH.exists()
    eval_data = None
    if has_eval_metrics:
        try:
            with open(EVAL_METRICS_PATH, "r") as f:
                eval_data = json.load(f)
        except Exception:
            pass

    st.markdown("### Run Evaluation")
    eval_col1, eval_col2 = st.columns([2, 1])
    with eval_col1:
        test_dir_input = st.text_input(
            "Evaluation Directory Path (e.g., test or validation split):",
            value="data/sample_dataset/test" if Path("data/sample_dataset/test").exists() else "data/images/val"
        )
    with eval_col2:
        st.write("")
        st.write("")
        run_eval_btn = st.button("🚀 Run Live Evaluation", type="primary")

    if run_eval_btn:
        if model is None:
            st.error("No model available to evaluate.")
        else:
            target_path = Path(test_dir_input)
            if not target_path.exists():
                st.error(f"Directory not found: {target_path}")
            else:
                with st.spinner(f"Evaluating model on '{target_path}'..."):
                    from evaluate import evaluate_dataset
                    eval_data = evaluate_dataset(
                        model=model,
                        data_dir=target_path,
                        labels_meta=labels_meta,
                        threshold=threshold,
                        output_dir=Path("artifacts")
                    )
                st.success("Evaluation complete! Metrics updated.")

    if eval_data is not None:
        st.markdown("---")
        st.markdown(f"### Evaluation Metrics Summary (`{eval_data.get('dataset_dir', '')}`)")

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Overall Accuracy", f"{eval_data.get('accuracy', 0)*100:.2f}%")
        with m2:
            st.metric("Macro Precision", f"{eval_data.get('precision_macro', 0):.4f}")
        with m3:
            st.metric("Macro Recall", f"{eval_data.get('recall_macro', 0):.4f}")
        with m4:
            st.metric("Macro F1-Score", f"{eval_data.get('f1_macro', 0):.4f}")
        with m5:
            roc_val = eval_data.get("roc_auc")
            if roc_val is not None:
                st.metric("ROC-AUC", f"{roc_val:.4f}")
            else:
                st.metric("ROC-AUC", "N/A", help=eval_data.get("roc_auc_note", "Not computed"))

        col_cm, col_roc = st.columns(2)

        with col_cm:
            st.subheader("Confusion Matrix")
            cm_img_path = Path("artifacts/confusion_matrix.png")
            if cm_img_path.exists():
                st.image(str(cm_img_path), width="stretch")
            else:
                st.write(eval_data.get("confusion_matrix", []))

        with col_roc:
            st.subheader("Receiver Operating Characteristic (ROC)")
            roc_img_path = Path("artifacts/roc_curve.png")
            if roc_img_path.exists():
                st.image(str(roc_img_path), width="stretch")
            else:
                st.info(eval_data.get("roc_auc_note", "ROC curve will be generated when binary evaluation contains both classes."))

        # Per-class table
        st.subheader("Per-Class Classification Report")
        per_class = eval_data.get("per_class", {})
        if per_class:
            df_pc = pd.DataFrame(per_class).T
            st.table(df_pc)

        # Misclassified images
        st.subheader("Misclassified Images Analysis")
        st.caption("Critical inspection of False Negatives (actual defects missed as good) and False Positives.")
        mis_list = eval_data.get("misclassified", [])

        if len(mis_list) == 0:
            st.success("Zero misclassifications on this evaluation split! (100% accuracy)")
        else:
            st.warning(f"Total misclassifications: {len(mis_list)} (False Negatives: {eval_data.get('false_negatives_count', 0)}, False Positives: {eval_data.get('false_positives_count', 0)})")
            mis_img_path = Path("artifacts/misclassified_samples.png")
            if mis_img_path.exists():
                st.image(str(mis_img_path), caption="Sample Misclassified Images", width="stretch")

            df_mis = pd.DataFrame([{
                "Filename": m["file_name"],
                "True Label": m["true_label"],
                "Predicted": m["pred_label"],
                "Confidence": f"{m['confidence']*100:.1f}%",
                "Full Path": m["file_path"]
            } for m in mis_list])
            st.dataframe(df_mis, width="stretch")

        # Training history curves
        if HISTORY_PATH.exists():
            st.markdown("---")
            st.subheader("Training History Curves")
            try:
                with open(HISTORY_PATH, "r") as f:
                    history = json.load(f)

                hist_col1, hist_col2 = st.columns(2)
                with hist_col1:
                    fig_loss, ax_l = plt.subplots(figsize=(6, 4))
                    ax_l.plot(history.get("loss", []), label="Train Loss", color="royalblue")
                    ax_l.plot(history.get("val_loss", []), label="Val Loss", color="crimson")
                    ax_l.set_title("Cross-Entropy Loss over Epochs")
                    ax_l.set_xlabel("Epoch")
                    ax_l.set_ylabel("Loss")
                    ax_l.legend()
                    ax_l.grid(True, alpha=0.3)
                    st.pyplot(fig_loss)

                with hist_col2:
                    fig_acc, ax_a = plt.subplots(figsize=(6, 4))
                    ax_a.plot(history.get("accuracy", []), label="Train Accuracy", color="royalblue")
                    ax_a.plot(history.get("val_accuracy", []), label="Val Accuracy", color="green")
                    ax_a.set_title("Accuracy over Epochs")
                    ax_a.set_xlabel("Epoch")
                    ax_a.set_ylabel("Accuracy")
                    ax_a.legend()
                    ax_a.grid(True, alpha=0.3)
                    st.pyplot(fig_acc)
            except Exception as e:
                st.caption(f"Could not render history curves: {e}")
    else:
        st.info("No evaluation data found. Run evaluation above or execute `python evaluate.py` from terminal.")


# ==============================================================
# PAGE 4: EXPLAINABILITY & GRAD-CAM HEATMAP
# ==============================================================
elif page == "Explainability & Grad-CAM Heatmap":
    st.header("Visual Explainability: Grad-CAM Activation Heatmaps")
    st.markdown("""
    Gradient-weighted Class Activation Mapping (Grad-CAM) generates coarse visual localization maps
    highlighting the regions of an image that contributed most heavily to the model's defect classification decision.
    """)

    st.warning("""
    ⚠️ **Computer Vision Engineering Notice: Binary Classification vs Anomaly Localization**
    - This model performs **whole-image binary classification** (predicting whether an entire manufactured component is defective or nominal).
    - Grad-CAM heatmaps are an **interpretability diagnostic** illustrating feature-level attention.
    - Grad-CAM is **NOT** a certified pixel-level defect segmentation mask or dimensional measurement tool.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        img_source_expl = st.file_uploader(
            "Upload image for Grad-CAM explainability analysis:",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"]
        )
        sample_neu = st.selectbox(
            "Or pick an existing sample image:",
            ["(None)"] + [str(p.as_posix()) for p in sorted(Path("archive/NEU-DET").glob("**/*.jpg"))[:6]] +
            [str(p.as_posix()) for p in sorted(Path("data").glob("**/*.png"))[:6]]
        )

    chosen_source = None
    if img_source_expl is not None:
        chosen_source = img_source_expl.getvalue()
    elif sample_neu != "(None)":
        chosen_source = sample_neu

    if chosen_source is not None and model is not None:
        target_size = tuple(labels_meta.get("input_shape", [224, 224])[:2])
        img_batch = load_and_preprocess_image(chosen_source, target_size=target_size)
        display_img = load_display_image(chosen_source)

        pred_res = predict_single_array(model, img_batch, labels_meta, threshold=threshold)

        with col1:
            st.image(display_img, caption="Original Input Image", width="stretch")
            st.markdown(f"**Predicted Class:** `{pred_res['pred_class'].upper()}` ({pred_res['confidence']*100:.1f}%)")

        with col2:
            alpha = st.slider("Heatmap Overlay Opacity (Alpha)", 0.1, 0.9, 0.45, 0.05)
            heatmap = generate_gradcam_heatmap(model, img_batch, pred_index=pred_res["pred_index"])

            if heatmap is not None:
                cam_image = overlay_heatmap_on_image(heatmap, display_img, alpha=alpha)
                st.image(cam_image, caption=f"Grad-CAM Attribution Overlay (Alpha={alpha})", width="stretch")

                st.subheader("Heatmap Intensity Distribution")
                fig_hm, ax_hm = plt.subplots(figsize=(5, 3))
                sns.heatmap(cv2.resize(heatmap, (28, 28)), cmap="jet", cbar=True, ax=ax_hm)
                ax_hm.axis("off")
                st.pyplot(fig_hm)
            else:
                st.info("Could not extract activation gradients for this architecture.")


# ==============================================================
# PAGE 5: DATASET ARCHITECTURE & RELIABILITY GUIDELINES
# ==============================================================
elif page == "Dataset Architecture & Reliability Guidelines":
    st.header("Dataset Architecture & Engineering Guidelines")

    st.markdown("""
    ### 1. Documented Dataset Folder Structure
    The Industrial Defect Detection System expects images organized into isolated splits:
    ```text
    data/
    ├── train/
    │   ├── defect/     # Defective manufacturing images (scratches, pits, inclusions, etc.)
    │   └── good/       # Nominal, defect-free manufactured images
    ├── val/
    │   ├── defect/     # Independent validation defect images
    │   └── good/       # Independent validation nominal images
    └── test/
        ├── defect/     # Unseen production test defect images
        └── good/       # Unseen production test nominal images
    ```

    ---

    ### 2. Supported Datasets & Category Mapping

    #### A. NEU-DET (Hot-Rolled Steel Strip Surface Defects)
    - **Source:** Northeastern University surface defect database (included in `archive/NEU-DET`).
    - **Classes:** 6 surface defect categories: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
    - **Binary Defect Detection Mapping:**
      - All 6 categories map to `defect`.
      - Augmented with high-fidelity, clearly-labeled clean steel surface images for `good`.
    - **Multi-Class Defect Detection Mapping:**
      - Retains all 6 defect categories to classify specific manufacturing failure modes.

    #### B. MVTec Anomaly Detection (MVTec AD)
    - Standard benchmark for industrial vision inspection (bottles, cables, capsules, hazelnuts, metal nuts, screws, tiles, etc.).
    - Category Mapping:
      - `<category>/train/good/` → `train/good/`
      - `<category>/test/good/` → partitioned between `val/good/` and `test/good/`
      - `<category>/test/<defect_type>/` → partitioned into `train/defect/`, `val/defect/`, and `test/defect/`.

    ---

    ### 3. Reliability & Leakage Safeguards
    1. **Strict Partitioning by Physical Part:**
       - Ensure images of the same physical unit or production batch are confined to a single split (train, val, or test).
       - Never place crops or augmentations of the same original photo across multiple splits.
    2. **Training-Only Augmentation:**
       - Data augmentation (rotation, zoom, horizontal flip) is strictly applied during `model.fit(..., training=True)`.
       - Validation and test datasets receive zero synthetic deformations.
    3. **No Training Accuracy Conflation:**
       - Always report test set accuracy and defect recall. Never present training accuracy as test performance.
    4. **False Negative Prioritization:**
       - In aerospace and automotive manufacturing, passing a defective part (False Negative) has catastrophic consequences, whereas rejecting a good part (False Positive) merely causes rework scrap cost.
       - Use the Decision Threshold slider to operate at an asymmetric risk profile.

    ---

    ### 4. Honest Industrial Limitations
    - **Binary Classification vs Anomaly Localization:** This model outputs whole-image pass/fail labels; it does not measure defect depth, micron-level crack length, or sub-pixel geometry.
    - **Lighting and Sensor Drift:** Changes in camera focal length, optical illumination angles, or lens contaminants will shift feature distributions and degrade accuracy.
    - **Regulatory Certification:** This system serves as an engineering prototype for defect screening. It is **not** certified under DO-178C or ISO 26262 for autonomous aircraft flight-critical hardware inspection without human QA sign-off.
    """)
