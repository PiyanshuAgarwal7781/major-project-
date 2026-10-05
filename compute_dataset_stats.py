"""
compute_dataset_stats.py
=========================
Run this AFTER split_dataset.py and BEFORE training -- and again any time
you change the preprocessing settings in config.py or re-split the data.

Computes per-channel mean/std over the TRAIN SPLIT ONLY (data/splits/train.csv,
so val/test pixels never influence normalisation), measured on exactly what
the network sees: the output of preprocessing.base_preprocess (crop ->
canonical resize -> colour normalisation -> optional CLAHE -> resize),
before augmentation and before Normalize.

Writes ./outputs/dataset_stats.json including a signature of the
preprocessing pipeline. config.py only loads the stats if that signature
matches the current settings, so stale stats can't be used by accident.

Usage:
    python compute_dataset_stats.py
"""

import csv
import json
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import CFG
from preprocessing import base_preprocess


def read_train_paths(train_root: str, splits_dir: str):
    manifest = os.path.join(splits_dir, "train.csv")
    if not os.path.isfile(manifest):
        raise SystemExit(f"{manifest} not found. Run `python split_dataset.py` first.")
    with open(manifest, newline="") as f:
        return [os.path.join(train_root, row["path"]) for row in csv.DictReader(f)]


def compute_stats(paths):
    running_sum = np.zeros(3, dtype=np.float64)
    running_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    print(f"Computing stats over {len(paths)} TRAIN-split images...")

    for path in tqdm(paths):
        with Image.open(path) as im:
            pil = base_preprocess(
                im,
                image_size=CFG.image_size,
                canon_size=CFG.canon_size,
                color_norm=CFG.color_norm,
                graham_sigma_frac=CFG.graham_sigma_frac,
                clahe_mode=CFG.clahe_mode,
                clahe_clip_limit=CFG.clahe_clip_limit,
                clahe_tile_grid_size=CFG.clahe_tile_grid_size,
            )

        arr = np.asarray(pil, dtype=np.float64) / 255.0   # match ToTensor scaling
        pixels = arr.reshape(-1, 3)

        running_sum += pixels.sum(axis=0)
        running_sq_sum += (pixels ** 2).sum(axis=0)
        pixel_count += pixels.shape[0]

    mean = running_sum / pixel_count
    variance = (running_sq_sum / pixel_count) - (mean ** 2)
    std = np.sqrt(np.clip(variance, a_min=1e-8, a_max=None))
    return mean.tolist(), std.tolist()


if __name__ == "__main__":
    paths = read_train_paths(CFG.train_root, CFG.splits_dir)
    mean, std = compute_stats(paths)

    print("\nComputed normalization stats (RGB order):")
    print(f"  mean = {mean}")
    print(f"  std  = {std}")

    os.makedirs(os.path.dirname(CFG.stats_path) or ".", exist_ok=True)
    with open(CFG.stats_path, "w") as f:
        json.dump(
            {
                "mean": mean,
                "std": std,
                "n_images": len(paths),
                "source": "data/splits/train.csv",
                "pipeline": CFG.pipeline_signature(),
            },
            f,
            indent=2,
        )

    print(f"\nSaved to {CFG.stats_path}")
    print("Config will auto-load these on the next run (signature must match).")