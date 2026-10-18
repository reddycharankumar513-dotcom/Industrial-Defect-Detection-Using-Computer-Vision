# Dataset Documentation & Structure Guide

This directory documents the expected dataset organization, dataset preparation utilities, and category mappings for industrial defect detection.

---

## 1. Standard Dataset Structure

The training and evaluation pipelines expect image files organized into isolated split directories with class-named subdirectories:

```text
data/images/
├── train/
│   ├── defect/     # Defective manufacturing parts (scratches, pits, inclusions, etc.)
│   └── good/       # Nominal, defect-free parts
├── val/
│   ├── defect/     # Validation defect images (used for EarlyStopping & checkpointing)
│   └── good/       # Validation nominal images
└── test/
    ├── defect/     # Completely held-out defect images for final reporting
    └── good/       # Completely held-out nominal images for final reporting
```

### Supported Image Formats
- JPEG (`.jpg`, `.jpeg`)
- PNG (`.png`)
- Bitmap (`.bmp`)
- TIFF (`.tiff`, `.tif`)
- WebP (`.webp`)

---

## 2. Dataset Preparation Utilities

We provide `prepare_dataset.py` to automate mapping from public benchmarks into the standard structure.

### A. NEU-DET (Hot-Rolled Steel Strip Surface Defects)
The NEU surface defect database consists of 1,800 grayscale/RGB images (200×200 pixels) across 6 defect classes:
- `crazing`
- `inclusion`
- `patches`
- `pitted_surface`
- `rolled-in_scale`
- `scratches`

#### Binary Defect Detection (`--mode neu_binary`):
In industrial binary screening, the primary goal is sorting defective components from nominal components.
Since NEU-DET only contains defect specimens, `prepare_dataset.py` maps all 6 defect classes to `defect`, and creates high-fidelity, clearly-labeled clean steel surface images for `good`:
```bash
python prepare_dataset.py --mode neu_binary --source_dir archive/NEU-DET --output_dir data/images
```

#### Multi-Class Defect Classification (`--mode neu_multiclass`):
If your objective is diagnosing specific failure modes, run:
```bash
python prepare_dataset.py --mode neu_multiclass --source_dir archive/NEU-DET --output_dir data/neu_multiclass
```

### B. MVTec Anomaly Detection (MVTec AD)
MVTec AD contains 15 categories (e.g. `bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`).

MVTec AD directory layout:
```text
<category>/
├── train/
│   └── good/
├── test/
│   ├── good/
│   ├── broken_large/
│   ├── contamination/
│   └── ...
└── ground_truth/
```

To map any MVTec AD category into the project's standard binary format:
```bash
python prepare_dataset.py --mode mvtec --source_dir /path/to/mvtec/bottle --output_dir data/images
```
- Maps `train/good` to `data/images/train/good/`.
- Partitions `test/good` between `val/good/` and `test/good/`.
- Partitions defect folders (`broken_large`, `scratch`, etc.) into `train/defect/`, `val/defect/`, and `test/defect/`.

---

## 3. Synthetic Sample Dataset Generator

For instant local unit testing and continuous integration without downloading gigabytes:
```bash
python generate_sample_data.py --output_dir data/sample_dataset --num_train 100 --num_val 30 --num_test 30
```
This generates realistic simulated metal surfaces (with brushed grain and sensor noise) and injects flaws (scratches, pits, inclusions, patches). A JSON manifest (`synthetic_manifest.json`) explicitly labels all samples as synthetic to prevent confusion with production data.

---

## 4. Reliability & Data Leakage Prevention

1. **Source Group Isolation:**
   - Always group images by the physical manufacturing part, ingot, or production batch.
   - If multiple inspection camera angles or time-lapse captures exist for a single part, **all of them must reside in the same split** (either all in `train` or all in `test`). Mixing photos of the same part across splits creates severe data leakage.
2. **Augmentation Isolation:**
   - Augmentation transforms (rotation, zoom, horizontal flip) are strictly applied only to training data during training steps (`training=True`).
   - Validation and test sets are evaluated in their raw captured state.
3. **Imbalance & Thresholding:**
   - In real-world aerospace and industrial production, nominal parts vastly outnumber defective parts (e.g., 99.5% good, 0.5% defective).
   - In such settings, accuracy is misleading; always evaluate Defect Recall (True Positive Rate) and tune the decision threshold to eliminate False Negatives.
