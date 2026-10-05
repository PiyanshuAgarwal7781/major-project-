"""
preprocessing.py
=================
Section 2: Custom Preprocessing & Augmentation Pipeline (REVISED again).

Why this revision: check_sources.py showed that in the merged dataset
Glaucoma / DR / Normal are all exactly 224x224 while Cataracts come in
256 / 512 / 2592x1728 / 2464x1632 with a different colour cast. A network
can score ~100% on Cataracts just by recognising resolution / blur / tint
instead of the lens. The pipeline is therefore made *source-invariant*:

  1. Adaptive (Otsu) ROI crop                       [unchanged]
  2. Resize EVERY image to a canonical S x S (INTER_AREA), then to the
     network size (bicubic) -> same resolution / blur statistics for all.
  3. Colour + illumination normalisation (Ben Graham's method by default):
         I' = 4*I - 4*GaussianBlur(I, sigma) + 128
     followed by a circular mask, so colour cast and camera vignetting
     can't identify the source. ("gray_world" and "none" also available.)
  4. Optional CLAHE (LAB or legacy green-channel), off by default because
     step 3 already normalises local contrast.
  5. Augmentation (train only): flip, rotation, stronger colour jitter and
     occasional Gaussian blur (hides residual sharpness cues).
  6. Normalisation with mean/std computed on the TRAIN split by
     compute_dataset_stats.py.

`base_preprocess` is the single deterministic part (steps 1-4). Both the
transform below and compute_dataset_stats.py call it, so the statistics
always match what the network really sees.
"""

import warnings
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


# --------------------------------------------------------------------- #
# Step 1: Circular fundus ROI auto-crop (ADAPTIVE)
# --------------------------------------------------------------------- #
def crop_fundus_roi(
    image_bgr: np.ndarray,
    min_background_fraction: float = 0.02,
) -> np.ndarray:
    """
    Crop tightly around the circular fundus region, discarding the black
    background that fundus cameras typically produce around the retina.

    Uses Otsu's method per image. If an image has little or no dark border
    (already cropped by the dataset provider) it is returned unchanged.
    Any degenerate case also returns the original image.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Fundus circle is the bright side; if Otsu inverted it, flip back.
    if mask.mean() > 127:
        mask = cv2.bitwise_not(mask)

    background_fraction = 1.0 - (np.count_nonzero(mask) / mask.size)
    if background_fraction < min_background_fraction:
        return image_bgr

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    coords = cv2.findNonZero(mask)
    if coords is None:
        return image_bgr

    x, y, w, h = cv2.boundingRect(coords)
    if w < 10 or h < 10:
        return image_bgr

    return image_bgr[y:y + h, x:x + w]


# --------------------------------------------------------------------- #
# Step 3: colour / illumination normalisation
# --------------------------------------------------------------------- #
def apply_ben_graham(
    image_bgr: np.ndarray,
    sigma_frac: float = 0.02,
    mask_radius_frac: float = 0.9,
) -> np.ndarray:
    """
    Ben Graham's preprocessing (Kaggle DR 2015): subtract the local average
    colour so every image is centred on mid-gray, then blank everything
    outside a circle. Removes global colour cast and uneven illumination,
    keeps vessels / lesions / disc structure.
    """
    h, w = image_bgr.shape[:2]
    sigma = max(1.0, sigma_frac * max(h, w))
    blurred = cv2.GaussianBlur(image_bgr, (0, 0), sigma)
    out = cv2.addWeighted(image_bgr, 4, blurred, -4, 128)

    mask = np.zeros((h, w), dtype=np.uint8)
    radius = int(min(h, w) / 2 * mask_radius_frac)
    cv2.circle(mask, (w // 2, h // 2), radius, 1, thickness=-1)
    out = np.where(mask[..., None] == 1, out, 128).astype(np.uint8)
    return out


def apply_gray_world(image_bgr: np.ndarray) -> np.ndarray:
    """Rescale each channel so all three have the same mean (retina pixels only)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 20
    if mask.sum() < 100:
        return image_bgr
    means = image_bgr[mask].reshape(-1, 3).mean(axis=0) + 1e-6
    scale = means.mean() / means
    out = np.clip(image_bgr.astype(np.float32) * scale[None, None, :], 0, 255)
    return out.astype(np.uint8)


# --------------------------------------------------------------------- #
# Step 4: CLAHE variants (optional)
# --------------------------------------------------------------------- #
def apply_lab_clahe(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """CLAHE on the L channel of LAB; colour channels untouched."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge([l_eq, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def apply_green_channel_clahe(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Legacy: green channel + CLAHE, replicated to 3 channels (drops colour)."""
    green = image_bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    green_eq = clahe.apply(green)
    return cv2.merge([green_eq, green_eq, green_eq])


# --------------------------------------------------------------------- #
# Deterministic part of the pipeline (steps 1-4)
# --------------------------------------------------------------------- #
def base_preprocess(
    pil_image: Image.Image,
    image_size: int = 300,
    canon_size: int = 224,
    color_norm: str = "ben_graham",
    graham_sigma_frac: float = 0.02,
    clahe_mode: str = "none",
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
) -> Image.Image:
    """PIL RGB in -> PIL RGB (image_size x image_size) out. No randomness."""
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. ROI crop
    bgr = crop_fundus_roi(bgr)

    # 2. canonical resolution (same blur / resolution statistics for all sources)
    if canon_size and canon_size > 0:
        bgr = cv2.resize(bgr, (canon_size, canon_size), interpolation=cv2.INTER_AREA)

    # 3. colour / illumination normalisation
    if color_norm == "ben_graham":
        bgr = apply_ben_graham(bgr, sigma_frac=graham_sigma_frac)
    elif color_norm == "gray_world":
        bgr = apply_gray_world(bgr)
    elif color_norm not in ("none", None):
        raise ValueError(f"Unknown color_norm: {color_norm!r}")

    # 4. optional CLAHE
    if clahe_mode == "lab":
        bgr = apply_lab_clahe(bgr, clahe_clip_limit, clahe_tile_grid_size)
    elif clahe_mode == "green":
        bgr = apply_green_channel_clahe(bgr, clahe_clip_limit, clahe_tile_grid_size)
    elif clahe_mode not in ("none", None):
        raise ValueError(f"Unknown clahe_mode: {clahe_mode!r}")

    out = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out.resize((image_size, image_size), Image.BICUBIC)


# --------------------------------------------------------------------- #
# Combined callable transform
# --------------------------------------------------------------------- #
class RetinalPreprocessTransform:
    """
    PIL (RGB) -> normalized torch tensor.

        base_preprocess -> [augmentation if train=True]
                        -> ToTensor -> Normalize(train-split mean/std)
    """

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(
        self,
        image_size: int = 300,
        train: bool = True,
        canon_size: int = 224,
        color_norm: str = "ben_graham",
        graham_sigma_frac: float = 0.02,
        clahe_mode: str = "none",
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        norm_mean: Optional[list] = None,
        norm_std: Optional[list] = None,
    ):
        self.image_size = image_size
        self.train = train
        self.canon_size = canon_size
        self.color_norm = color_norm
        self.graham_sigma_frac = graham_sigma_frac
        self.clahe_mode = clahe_mode
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size

        if norm_mean is None or norm_std is None:
            warnings.warn(
                "RetinalPreprocessTransform: no computed norm_mean/norm_std "
                "provided -- falling back to ImageNet stats. Run "
                "compute_dataset_stats.py first.",
                stacklevel=2,
            )
            norm_mean = self.IMAGENET_MEAN
            norm_std = self.IMAGENET_STD

        self.norm_mean = norm_mean
        self.norm_std = norm_std

        # Rotation fill = dataset mean colour (~mid-gray after Ben Graham),
        # so rotated corners don't reintroduce a black-border artifact.
        fill_255 = tuple(int(round(m * 255)) for m in norm_mean)

        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=20, fill=fill_255),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3
            ),
        ])

        self.to_tensor_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std),
        ])

    def __call__(self, pil_image: Image.Image) -> torch.Tensor:
        pil_out = base_preprocess(
            pil_image,
            image_size=self.image_size,
            canon_size=self.canon_size,
            color_norm=self.color_norm,
            graham_sigma_frac=self.graham_sigma_frac,
            clahe_mode=self.clahe_mode,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_tile_grid_size=self.clahe_tile_grid_size,
        )

        if self.train:
            pil_out = self.augment(pil_out)

        return self.to_tensor_normalize(pil_out)


def build_transforms(cfg) -> Tuple["RetinalPreprocessTransform", "RetinalPreprocessTransform"]:
    """Factory returning (train_transform, eval_transform) from a Config."""
    common = dict(
        image_size=cfg.image_size,
        canon_size=getattr(cfg, "canon_size", 224),
        color_norm=getattr(cfg, "color_norm", "ben_graham"),
        graham_sigma_frac=getattr(cfg, "graham_sigma_frac", 0.02),
        clahe_mode=getattr(cfg, "clahe_mode", "none"),
        clahe_clip_limit=cfg.clahe_clip_limit,
        clahe_tile_grid_size=cfg.clahe_tile_grid_size,
        norm_mean=getattr(cfg, "norm_mean", None),
        norm_std=getattr(cfg, "norm_std", None),
    )
    return (
        RetinalPreprocessTransform(train=True, **common),
        RetinalPreprocessTransform(train=False, **common),
    )