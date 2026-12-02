# Industrial Defect Detection System (Computer Vision & Transfer Learning)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.15+](https://img.shields.io/badge/tensorflow-2.15%2B-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade **Industrial Defect Detection System** built with **MobileNetV2 Transfer Learning**. Designed for automated visual quality assurance on manufacturing lines, providing real-time single and batch part inspection, model evaluation diagnostics, explainability heatmaps (Grad-CAM), and CSV audit exports.

---

## 1. Problem Statement & Architecture

Manual visual inspection of manufactured products is labor-intensive, error-prone, and susceptible to inspector fatigue. In high-reliability manufacturing (such as aerospace, automotive, and metallurgy), undetected flaws can lead to structural failures, while unnecessary part rejection leads to high scrap and rework costs.

This project delivers a complete deep learning computer vision pipeline that:
1. **Safely Ingests & Preprocesses Images:** Validates corrupt or unsupported image formats across single uploads, batches, and directories.
2. **Employs Transfer Learning:** Uses a lightweight, high-throughput **MobileNetV2** backbone pretrained on ImageNet for efficient edge and line-side deployment.
3. **Guarantees Evaluation Integrity:** Isolates data augmentation to training only, enforces part-level split isolation to eliminate data leakage, and reports test set performance instead of training accuracy.
4. **Delivers Actionable QA Diagnostics:** Calculates Confusion Matrices, Precision, Recall, F1-Scores, ROC-AUC, False Negative counts, and Grad-CAM visual attention overlays.
5. **Provides an Interactive Streamlit Dashboard:** For operator inspection, batch CSV auditing, and quality engineering diagnostics.

```
                              +----------------------------+
                              |   Industrial Part Image    |
                              +--------------+-------------+
                                             |
                                             v
                              +----------------------------+
                              | Image Format & Corrupt     |
                              | Validation (OpenCV/Pillow) |
                              +--------------+-------------+
                                             |
                                             v
                              +----------------------------+
                              | MobileNetV2 Preprocessing  |
                              | Resizing (224x224), [-1, 1]|
                              +--------------+-------------+
                                             |
                                             v
                 +-------------------------------------------------------+
                 |  MobileNetV2 Feature Extractor (Frozen / Fine-Tuned)  |
                 +---------------------------+---------------------------+
                                             |
                                             v
                 +-------------------------------------------------------+
                 | GlobalAvgPool2D -> BatchNorm -> Dropout(0.3) ->       |
                 | Dense(64, ReLU) -> Dropout(0.2) -> Dense(1, Sigmoid)  |
                 +---------------------------+---------------------------+
                                             |
                     +-----------------------+-----------------------+
                     |                                               |
                     v                                               v
       +----------------------------+                 +----------------------------+
       |   Classification Output    |                 |   Grad-CAM Explainability  |
       | P(Good) >= Threshold -> OK |                 | Coarse Feature Activation  |
       | P(Good) < Threshold -> DEF |                 | Heatmap Overlay            |
       +----------------------------+                 +----------------------------+
```

---

## 2. Technology Stack

- **Deep Learning Framework:** TensorFlow 2.15+ / Keras 3
- **Base Architecture:** MobileNetV2 (ImageNet pretrained with offline fallback)
- **Computer Vision & Image Processing:** OpenCV 4.8+, Pillow 10.0+
- **Data Manipulation & Metrics:** NumPy, Pandas, Scikit-learn
- **Interactive Web Interface:** Streamlit 1.30+
- **Visualization:** Matplotlib, Seaborn
- **Automated Testing:** Pytest

---

## 3. Dataset Support & Folder Structure

The system supports standard directory-based datasets, public benchmarks (**NEU-DET**, **MVTec AD**), and synthetic sample data.

### Standard Folder Layout
```text
data/images/
├── train/
│   ├── defect/     # Defective part images
│   └── good/       # Nominal part images
├── val/
│   ├── defect/     # Validation defect images (EarlyStopping)
│   └── good/       # Validation nominal images
└── test/
    ├── defect/     # Held-out test defect images
    └── good/       # Held-out test nominal images
```

### Supported Benchmarks

#### 1. NEU-DET (Hot-Rolled Steel Strip Surface Defects)
Supplied in `archive/NEU-DET`, containing 6 defect types: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- **Binary Classification (Defect vs Good):** Maps all 6 defect categories to `defect` and supplements with realistic, clearly-labeled clean steel surfaces for `good`:
  ```bash
  python prepare_dataset.py --mode neu_binary --source_dir archive/NEU-DET --output_dir data/images
  ```
- **Multi-Class Defect Classification:** Preserves all 6 defect classes:
  ```bash
  python prepare_dataset.py --mode neu_multiclass --source_dir archive/NEU-DET --output_dir data/neu_multiclass
  ```

#### 2. MVTec Anomaly Detection (MVTec AD)
Converts any MVTec AD category directory (e.g. `bottle`, `cable`, `tile`) into the standard binary format without data leakage:
```bash
python prepare_dataset.py --mode mvtec --source_dir /path/to/mvtec/bottle --output_dir data/images
```

#### 3. Synthetic Sample Generator (Zero Download)
Generate realistic simulated brushed-metal surfaces with injected defects (scratches, pits, inclusions, patches):
```bash
python generate_sample_data.py --output_dir data/sample_dataset --num_train 100 --num_val 30 --num_test 30
```

---

## 4. Installation & Setup

### Prerequisites
- Python 3.11+
- Git

### Exact Setup Commands

1. **Clone repository and navigate to folder:**
   ```bash
   cd project_b_industrial_defect_detection
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 5. Training Pipeline

Train the MobileNetV2 model using transfer learning:

```bash
# Standard training on prepared binary dataset (10 epochs)
python train.py --data_dir data/images --epochs 10 --batch_size 32

# With optional fine-tuning of upper MobileNetV2 layers
python train.py --data_dir data/images --epochs 8 --fine_tune_epochs 4 --fine_tune_lr 1e-5

# Quick verification on synthetic sample dataset
python train.py --data_dir data/sample_dataset --epochs 3 --batch_size 16
```

### Training CLI Options:
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data_dir` | `data/images` | Root directory containing `train/` and `val/` |
| `--train_dir` | `None` | Explicit training directory (overrides data_dir) |
| `--val_dir` | `None` | Explicit validation directory (overrides data_dir) |
| `--output_model` | `artifacts/defect_classifier.keras` | Destination model path |
| `--output_labels` | `artifacts/class_labels.json` | Label mapping JSON output |
| `--output_config` | `artifacts/config.json` | Training hyperparameters JSON |
| `--output_history`| `artifacts/training_history.json` | Loss/accuracy history JSON |
| `--epochs` | `10` | Initial head training epochs |
| `--fine_tune_epochs` | `0` | Unfrozen top layer fine-tuning epochs |
| `--batch_size` | `32` | Training mini-batch size |
| `--learning_rate` | `0.001` | Adam learning rate |
| `--weights` | `imagenet` | `imagenet` or `none` (offline random init fallback) |

---

## 6. Model Evaluation & Diagnostics

Evaluate the model on an independent test set:

```bash
python evaluate.py --data_dir data/images/test --model artifacts/defect_classifier.keras --threshold 0.5
```

### Outputs Generated in `artifacts/`:
- `eval_metrics.json`: Accuracy, Precision, Recall, F1, Support, and ROC-AUC metrics.
- `confusion_matrix.png`: High-resolution Seaborn annotated confusion matrix heatmap.
- `roc_curve.png`: Receiver Operating Characteristic curve with operating point.
- `misclassified_samples.png`: Visual gallery of false negatives and false positives.
- `misclassified.csv`: Tabular export of misclassified filenames and confidence scores.

### Asymmetric Decision Thresholding
In safety-critical manufacturing, the cost of a **False Negative** (shipping a cracked or defective part) is catastrophic, whereas a **False Positive** (flagging a good part for manual inspection) costs only brief operator review. You can adjust `--threshold`:
```bash
# Prioritize Defect Recall (strict safety profile):
python evaluate.py --data_dir data/images/test --threshold 0.35
```

---

## 7. Vercel Web Deployment & Streamlit Dashboard

### Option A: Vercel Web Dashboard & Serverless API (Production Cloud Ready)
Because Vercel serverless functions have a 250 MB bundle limit and do not run persistent Streamlit WebSocket servers, this repository includes a lightweight **Vercel-native web dashboard** (`public/`) and **Node.js Serverless API** (`api/health.js`, `api/artifacts.js`, `api/inspect.js`) configured via `vercel.json`.

- **Run locally:**
  ```bash
  npm run build
  npm run dev
  ```
  Then open `http://localhost:3000`.
- **Run web API tests:**
  ```bash
  npm test
  ```
- **Deploy to Vercel:**
  1. Import the GitHub repository in the Vercel dashboard (or run `vercel --prod` from the project root).
  2. Vercel automatically executes `node scripts/build.mjs`, serves `public/`, and exposes `/api/health`, `/api/artifacts`, and `/api/inspect`.

### Option B: Local Streamlit + TensorFlow Dashboard
Launch the local Keras inference and gradient-based Grad-CAM dashboard:

```bash
streamlit run app.py
```

### Dashboard Features:
1. **Single Image Inspection:**
   - Real-time format and corruption validation.
   - Classification prediction badge (`DEFECT DETECTED` vs `PART NOMINAL`).
   - Confidence score and probability distribution chart.
   - Live Grad-CAM coarse attribution preview.
2. **Batch Inspection & CSV Audit Export:**
   - Multi-image drag-and-drop batch scanning with progress tracking.
   - Aggregate KPI cards: Total Scanned, Good Count, Defect Count, Defect Rate %.
   - Filterable results table with confidence scores.
   - One-click **Download Batch Results as CSV**.
3. **Model Evaluation & Diagnostics:**
   - Live evaluation execution on any directory.
   - Interactive Confusion Matrix, ROC Curve, and Classification Report.
   - Misclassified image gallery highlighting False Negatives.
   - Training loss and accuracy epoch curves.
4. **Explainability & Grad-CAM Heatmaps:**
   - Side-by-side original image, activation heatmap, and blended overlay.
   - Interactive opacity alpha slider.
5. **Dataset Architecture & Reliability Guidelines:**
   - In-app documentation of split hygiene and industrial safety principles.

---

## 8. Running Automated Tests

Run the complete automated test suite with pytest:

```bash
python -m pytest tests/ -v
```

The test suite covers:
- Image format validation and corruption rejection (`tests/test_preprocessing.py`)
- RGBA alpha-blending, grayscale conversion, and normalization (`tests/test_preprocessing.py`)
- Augmentation isolation verification (`tests/test_preprocessing.py`)
- Binary and multi-class model architecture construction (`tests/test_model.py`)
- Offline fallback when pretrained weights are unavailable (`tests/test_model.py`)
- Directory validation and end-to-end training pipeline (`tests/test_train_pipeline.py`)
- Confusion Matrix, F1, and single-class edge cases in evaluation (`tests/test_evaluate.py`)
- App prediction helpers, threshold sliders, and CSV export formatting (`tests/test_app_helpers.py`)

---

## 9. Reliable Engineering Principles

1. **Data Leakage Safeguards:**
   - Physical part images are partitioned by source lot/batch. Images of the same specimen never span both train and test splits.
2. **Augmentation Strictly Isolated:**
   - Spatial augmentations (rotation, zoom, flips) are executed exclusively on `train_ds`. Validation and test splits receive pure raw images normalized by MobileNetV2 scaling.
3. **No Training Conflation:**
   - Training accuracy is never reported as model capability. All claims are grounded on the held-out test split.
4. **Explainability Boundaries:**
   - Grad-CAM heatmaps highlight receptive field features influencing classification. They are coarse attribution maps and are **not** sub-pixel defect boundary segmentations.
5. **Graceful Fault Tolerance:**
   - If ImageNet weights cannot be retrieved over network, the system logs a clean warning and falls back to random initialization without crashing.

---

## 10. Honest Industrial Limitations

- **Binary Classification vs Anomaly Localization:** This model produces an image-level label (Defect vs Good). It does not compute dimensional CAD tolerances, crack depth, or pixel-level geometric bounding polygons.
- **Sensor Drift & Illumination Shift:** Transfer learning models are sensitive to changes in optical lux, strobe angle, focal blur, and surface oil films. Deployment in a new manufacturing cell requires domain calibration and transfer retraining.
- **False Negative Risk:** Machine learning models are probabilistic. In life-critical aerospace applications (e.g. turbine blisks, wing spars), this system serves as a first-pass screening filter and **is not certified** under DO-178C or ISO 26262 for autonomous sign-off without human QA oversight.
