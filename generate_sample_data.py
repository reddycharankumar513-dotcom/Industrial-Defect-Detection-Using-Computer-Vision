"""
Synthetic Industrial Defect Sample Image Generator.

Generates clearly labeled synthetic sample images for unit testing, demonstration,
and development when external production datasets are not yet acquired.

Features:
- Realistic simulated industrial surfaces (brushed metallic steel, lighting gradients, grain noise)
- Synthesized defect types:
  * Scratches (linear structural cuts across surface)
  * Pits / Porosity (clustered dark indentation voids)
  * Inclusions (high-contrast foreign particle spots)
  * Patches / Thermal burns (diffuse irregular surface discolorations)
- Clearly labeled in image headers and manifest as SYNTHETIC to prevent confusion with certified inspection data.
- Organizes directly into standard `train/`, `val/`, and `test/` splits.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np
from PIL import Image, ImageDraw


def generate_clean_surface(
    width: int = 224,
    height: int = 224,
    base_gray: int = 170,
    rng: random.Random = None
) -> np.ndarray:
    """
    Generate a clean industrial metal surface texture with subtle grain and lighting gradient.
    """
    if rng is None:
        rng = random.Random()

    # Base intensity with random fluctuation
    bg_val = rng.randint(base_gray - 20, base_gray + 20)
    img = np.full((height, width), bg_val, dtype=np.float32)

    # Add directional brushed texture (horizontal/subtle angled striations)
    angle = rng.uniform(-5.0, 5.0)
    noise_lines = rng.randint(25, 45)
    for _ in range(noise_lines):
        y = rng.randint(0, height - 1)
        intensity = rng.uniform(-15, 15)
        thickness = rng.randint(1, 3)
        cv2.line(img, (0, int(y)), (width - 1, int(y + angle)), (intensity,), thickness)

    # Add Gaussian sensor noise
    sensor_noise = np.random.normal(0, 4.0, (height, width)).astype(np.float32)
    img = img + sensor_noise

    # Subtle lighting vignette / gradient
    X, Y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    gradient = 1.0 - 0.15 * (X**2 + Y**2)
    img = img * gradient

    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def inject_defect(
    surface: np.ndarray,
    defect_type: str = "random",
    rng: random.Random = None
) -> Tuple[np.ndarray, str]:
    """
    Inject a realistic industrial surface flaw into a clean surface.
    Defect types: 'scratch', 'pit', 'inclusion', 'patch'.
    """
    if rng is None:
        rng = random.Random()

    defect_types = ["scratch", "pit", "inclusion", "patch"]
    if defect_type == "random" or defect_type not in defect_types:
        defect_type = rng.choice(defect_types)

    h, w = surface.shape[:2]
    defective = surface.copy()

    if defect_type == "scratch":
        # Draw 1 to 3 scratch lines
        num_scratches = rng.randint(1, 3)
        for _ in range(num_scratches):
            x1, y1 = rng.randint(15, w - 15), rng.randint(15, h - 15)
            length = rng.randint(30, int(w * 0.75))
            theta = rng.uniform(0, 2 * math.pi)
            x2 = int(np.clip(x1 + length * math.cos(theta), 0, w - 1))
            y2 = int(np.clip(y1 + length * math.sin(theta), 0, h - 1))
            scratch_color = (rng.randint(20, 60), rng.randint(20, 60), rng.randint(20, 60))
            cv2.line(defective, (x1, y1), (x2, y2), scratch_color, thickness=rng.randint(1, 3), lineType=cv2.LINE_AA)

    elif defect_type == "pit":
        # Clustered dark speckles / corrosion pits
        cx, cy = rng.randint(40, w - 40), rng.randint(40, h - 40)
        num_specks = rng.randint(10, 30)
        for _ in range(num_specks):
            px = int(np.clip(cx + rng.gauss(0, 15), 0, w - 1))
            py = int(np.clip(cy + rng.gauss(0, 15), 0, h - 1))
            radius = rng.randint(1, 4)
            color = (rng.randint(15, 50), rng.randint(15, 50), rng.randint(15, 50))
            cv2.circle(defective, (px, py), radius, color, -1)

    elif defect_type == "inclusion":
        # Dark irregular foreign particle
        cx, cy = rng.randint(40, w - 40), rng.randint(40, h - 40)
        pts = []
        for i in range(8):
            ang = i * (2 * math.pi / 8) + rng.uniform(-0.2, 0.2)
            rad = rng.uniform(8, 22)
            pts.append([int(cx + rad * math.cos(ang)), int(cy + rad * math.sin(ang))])
        cv2.fillPoly(defective, [np.array(pts, dtype=np.int32)], (rng.randint(15, 45), rng.randint(15, 45), rng.randint(15, 45)))

    elif defect_type == "patch":
        # Discolored irregular oxidation or thermal patch
        cx, cy = rng.randint(50, w - 50), rng.randint(50, h - 50)
        rx, ry = rng.randint(20, 45), rng.randint(20, 45)
        overlay = defective.copy()
        cv2.ellipse(overlay, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, (50, 45, 40), -1)
        alpha = rng.uniform(0.4, 0.7)
        cv2.addWeighted(overlay, alpha, defective, 1 - alpha, 0, defective)

    return defective, defect_type


def generate_synthetic_dataset(
    output_dir: str = "data/sample_dataset",
    num_train: int = 100,
    num_val: int = 30,
    num_test: int = 30,
    img_size: Tuple[int, int] = (224, 224),
    seed: int = 42
) -> Path:
    """
    Generate synthetic industrial defect dataset with train, val, and test splits.
    Equal 50/50 split between 'good' and 'defect'.
    """
    root = Path(output_dir)
    rng = random.Random(seed)
    np.random.seed(seed)

    splits = {
        "train": num_train,
        "val": num_val,
        "test": num_test
    }

    manifest: List[dict] = []

    for split_name, total_samples in splits.items():
        n_good = total_samples // 2
        n_defect = total_samples - n_good

        good_dir = root / split_name / "good"
        defect_dir = root / split_name / "defect"
        good_dir.mkdir(parents=True, exist_ok=True)
        defect_dir.mkdir(parents=True, exist_ok=True)

        # Generate good samples
        for i in range(n_good):
            img = generate_clean_surface(img_size[0], img_size[1], rng=rng)
            fname = f"synthetic_good_{i+1:04d}.png"
            path = good_dir / fname
            Image.fromarray(img).save(path)
            manifest.append({
                "path": str(path.as_posix()),
                "split": split_name,
                "label": "good",
                "is_synthetic": True,
                "defect_type": "none"
            })

        # Generate defective samples
        for i in range(n_defect):
            clean = generate_clean_surface(img_size[0], img_size[1], rng=rng)
            defective, dtype = inject_defect(clean, rng=rng)
            fname = f"synthetic_defect_{i+1:04d}.png"
            path = defect_dir / fname
            Image.fromarray(defective).save(path)
            manifest.append({
                "path": str(path.as_posix()),
                "split": split_name,
                "label": "defect",
                "is_synthetic": True,
                "defect_type": dtype
            })

    # Save manifest and metadata
    manifest_path = root / "synthetic_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "dataset_name": "Synthetic Industrial Surface Defect Dataset",
            "purpose": "Unit testing, demonstration, and local prototyping",
            "is_synthetic": True,
            "disclaimer": "This synthetic dataset is for development and software validation only. Not certified for flight or production.",
            "counts": splits,
            "samples": manifest
        }, f, indent=2)

    print(f"Generated synthetic dataset in '{root}' ({sum(splits.values())} total images).")
    print(f"Manifest written to '{manifest_path}'.")
    return root


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic industrial surface defect images for testing.")
    parser.add_argument("--output_dir", default="data/sample_dataset", help="Output directory")
    parser.add_argument("--num_train", type=int, default=100, help="Total training images (half good, half defect)")
    parser.add_argument("--num_val", type=int, default=30, help="Total validation images")
    parser.add_argument("--num_test", type=int, default=30, help="Total test images")
    parser.add_argument("--size", type=int, default=224, help="Image resolution width and height")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        img_size=(args.size, args.size),
        seed=args.seed
    )


if __name__ == "__main__":
    main()
