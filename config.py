"""
config.py
=========
Central configuration for Retinal-SwinNet.

Keeping every hyperparameter, path, and architectural constant in one place
means the training script, the model, and the paper-section generator all
read from a single source of truth -- important for reproducibility when
this project gets written up for the IEEE submission.

REVISED (split): the merged dataset in `train_root` is split into
train/val/test by `split_dataset.py` (CSV manifests in `splits_dir`).

REVISED (three datasets): `RETINA_DATASET=three` switches every script to the
pooled A+B+C folder (data/splitsOfThree) with its own splits, normalisation
stats, checkpoints and outputs. Without the variable nothing changes.

REVISED (source-invariant preprocessing): check_sources.py showed that
Glaucoma / DR / Normal are all 224x224 while Cataracts come in other
resolutions with a different colour cast. To stop the network from
recognising the *source* instead of the disease, preprocessing now
  * resizes every image to a canonical resolution (`canon_size`) first,
  * removes colour cast / illumination with `color_norm`
    ("ben_graham" | "gray_world" | "none"),
  * makes CLAHE optional (`clahe_mode`: "lab" | "green" | "none").
`outputs/dataset_stats.json` now stores a signature of this pipeline; if it
doesn't match the current settings the stats are ignored and train.py
refuses to start until you re-run compute_dataset_stats.py.
"""

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    # Merged Dataset A + B. SOURCE that split_dataset.py splits into
    # train / val / test.
    train_root: str = "./data/train"

    # Old independent Dataset C folder. NOT used by the current pipeline
    # (kept only so old scripts don't break).
    test_root: str = "./data/test"

    # Where split_dataset.py writes train.csv / val.csv / test.csv
    splits_dir: str = "./data/splits"

    # Dataset profile (set with the environment variable RETINA_DATASET):
    #   "ab"    (default) : merged A+B in ./data/train, results in ./outputs, ./checkpoints
    #   "three"           : pooled A+B+C in ./data/splitsOfThree, results in
    #                       ./outputs_three and ./checkpoints_three (old results stay untouched)
    dataset_profile: str = "ab"

    # Split ratios: 80% train / 10% val / 10% test
    split_val_frac: float = 0.10
    split_test_frac: float = 0.10

    # Max hamming distance (out of 256 bits) for two images to be treated
    # as near-duplicates and kept in the same split.
    split_hash_threshold: int = 12

    # 4-class ocular disease classification
    class_names: List[str] = field(default_factory=lambda: [
        "Glaucoma",
        "Cataracts",
        "Diabetic_Retinopathy",
        "Normal"
    ])

    num_classes: int = 4

    image_size: int = 300                     # EfficientNet-B3 native res
    val_split: float = 0.15                   # legacy; unused (see split_val_frac)
    num_workers: int = 4
    batch_size: int = 16

    # ------------------------------------------------------------------ #
    # Preprocessing (Section 2)
    # ------------------------------------------------------------------ #
    # Every image is squeezed to canon_size x canon_size (INTER_AREA) before
    # anything else, then resized to image_size (bicubic). This gives all
    # classes the same resolution / blur statistics. Set 0 to disable.
    canon_size: int = 224

    # Colour / illumination normalisation:
    #   "ben_graham" : I' = 4*I - 4*GaussianBlur(I) + 128, circular mask
    #   "gray_world" : per-channel rescale to a common mean
    #   "none"       : off
    color_norm: str = "ben_graham"
    graham_sigma_frac: float = 0.02           # sigma = frac * canon_size (~4.5 px)

    # Optional CLAHE after colour normalisation:
    #   "lab" (L-channel), "green" (legacy green-channel), "none"
    # Ben Graham already boosts local contrast, so CLAHE is off by default.
    clahe_mode: str = "none"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple = (8, 8)

    # Per-dataset normalization stats. Populated automatically in
    # __post_init__ from `stats_path` IF the stored pipeline signature
    # matches the current settings (generate with compute_dataset_stats.py).
    norm_mean: Optional[List[float]] = None
    norm_std: Optional[List[float]] = None
    stats_path: str = "./outputs/dataset_stats.json"

    # ------------------------------------------------------------------ #
    # Model (Section 3)
    # ------------------------------------------------------------------ #
    # "hybrid"   : EfficientNet-B3 + Swin with cross-attention (the paper model)
    # "concat"   : both branches, plain concatenation (no cross-attention)
    # "cnn_only" : EfficientNet-B3 only
    # "swin_only": Swin only
    model_mode: str = "hybrid"
    cnn_backbone_name: str = "efficientnet_b3"
    swin_backbone_name: str = "swin_t"         # swin_t (fast) or swin_b (larger)
    fused_dim: int = 512
    cross_attn_heads: int = 8
    classifier_hidden_dim: int = 128
    dropout_1: float = 0.4
    dropout_2: float = 0.2

    # ------------------------------------------------------------------ #
    # Loss (Section 4)
    # ------------------------------------------------------------------ #
    focal_gamma: float = 2.0
    label_smoothing: float = 0.1

    # ------------------------------------------------------------------ #
    # Optimizer / Scheduler (Section 4)
    # ------------------------------------------------------------------ #
    lr_head: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    scheduler_T0: int = 10
    scheduler_Tmult: int = 2

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    num_epochs: int = 100                      # upper bound; early stopping usually ends sooner
    early_stop_patience: int = 10              # epochs without val macro-F1 improvement
    min_epochs: int = 10                       # never stop before this epoch
    seed: int = 42
    device: str = "cuda"                       # falls back to cpu automatically

    # ------------------------------------------------------------------ #
    # Checkpointing (Section 5)
    # ------------------------------------------------------------------ #
    checkpoint_dir: str = "./checkpoints"
    latest_ckpt_name: str = "latest_checkpoint.pth"
    best_ckpt_name: str = "best_model.pth"

    # ------------------------------------------------------------------ #
    # Outputs (metrics, XAI, paper text)
    # ------------------------------------------------------------------ #
    output_dir: str = "./outputs"

    # ------------------------------------------------------------------ #
    def pipeline_signature(self) -> dict:
        """Everything that changes the pixel values the network sees."""
        sig = {
            "image_size": self.image_size,
            "canon_size": self.canon_size,
            "color_norm": self.color_norm,
            "graham_sigma_frac": self.graham_sigma_frac,
            "clahe_mode": self.clahe_mode,
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_grid_size": list(self.clahe_tile_grid_size),
        }
        return json.loads(json.dumps(sig))

    def __post_init__(self):
        # --- dataset profile switch (applied first so every path below follows it) ---
        profile = os.environ.get("RETINA_DATASET", self.dataset_profile).strip().lower()
        if profile not in ("ab", "three"):
            raise ValueError(f"RETINA_DATASET must be 'ab' or 'three', got {profile!r}")
        self.dataset_profile = profile
        if profile == "three":
            self.train_root = "./data/splitsOfThree"
            self.splits_dir = "./data/splitsOfThree/splits"
            self.stats_path = "./outputs_three/dataset_stats.json"
            self.checkpoint_dir = "./checkpoints_three"
            self.output_dir = "./outputs_three"

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        if self.norm_mean is None and os.path.exists(self.stats_path):
            with open(self.stats_path, "r") as f:
                stats = json.load(f)
            if stats.get("pipeline") == self.pipeline_signature():
                self.norm_mean = stats["mean"]
                self.norm_std = stats["std"]
            else:
                print(
                    "[Config] WARNING: dataset_stats.json was computed with a "
                    "different preprocessing pipeline -- ignoring it. "
                    "Run `python compute_dataset_stats.py` before training."
                )


CFG = Config()