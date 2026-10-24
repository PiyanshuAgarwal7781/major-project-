"""
paper_generator.py
===================
Section 7: IEEE Paper Section Generator.

Produces draft Markdown text -- Abstract, Methodology (with LaTeX-ready
equations), and an Experimental Setup / Results table skeleton -- meant
to be copy-edited and pasted into an IEEE conference/journal LaTeX
template (e.g. IEEEtran.cls).

REVISED: describes the current protocol -- Datasets A and B merged into one
pool and split ONCE into train/val/test (80/10/10, stratified, group-aware)
-- and the source-invariant preprocessing pipeline. Preprocessing text is
generated from the Config, so it always matches what was actually run.

This is a first-draft generator, not a substitute for actually writing
and validating the paper. Verify every claim against outputs/.
"""

import json
import os
from typing import Dict


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}\\%" if x == x else "N/A"


def _split_meta(cfg) -> dict:
    path = os.path.join(getattr(cfg, "splits_dir", "./data/splits"), "split_meta.json")
    if os.path.isfile(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _pool_desc(cfg) -> str:
    """Which source datasets were merged (follows the dataset profile)."""
    return "Datasets A, B, and C" if getattr(cfg, "dataset_profile", "ab") == "three" else "Datasets A and B"


def _preproc_summary(cfg) -> str:
    """One-sentence plain-text description of the preprocessing actually used."""
    parts = ["adaptive circular ROI cropping"]
    if getattr(cfg, "canon_size", 0):
        parts.append(f"resizing to a canonical {cfg.canon_size}x{cfg.canon_size} resolution")
    cn = getattr(cfg, "color_norm", "none")
    if cn == "ben_graham":
        parts.append("local-average colour subtraction (Ben Graham normalisation)")
    elif cn == "gray_world":
        parts.append("gray-world colour normalisation")
    cm = getattr(cfg, "clahe_mode", "none")
    if cm == "lab":
        parts.append("CLAHE on the LAB lightness channel")
    elif cm == "green":
        parts.append("green-channel CLAHE")
    return ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]


def generate_abstract(cfg, report: Dict) -> str:
    acc = report.get("overall_test_accuracy", None)
    macro_f1 = report.get("macro_f1", None)

    acc_str = _fmt_pct(acc) if acc is not None else "[TEST\\_ACCURACY]"
    f1_str = f"{macro_f1:.3f}" if macro_f1 is not None else "[MACRO\\_F1]"

    return f"""## Abstract

**Objectives:** Automated multi-class ocular disease screening from color
fundus photography remains constrained by the trade-off between diagnostic
accuracy and clinical interpretability. This work investigates a
four-class retinal disease classification task involving Glaucoma,
Cataracts, Diabetic Retinopathy, and Normal retinal images, with emphasis
on preventing the network from exploiting dataset-specific acquisition
cues and on interpretable predictions.

**Proposed Method:** We introduce Retinal-SwinNet, a hybrid architecture
that couples a pre-trained EfficientNet-B3 branch for local lesion-level
feature extraction with a pre-trained Swin-Transformer branch for global
structural context through shifted-window self-attention. A bidirectional
cross-attention fusion layer allows convolutional and transformer
representations to mutually query one another before classification.
Inputs pass through a source-invariant preprocessing pipeline
({_preproc_summary(cfg)}). Training uses a class-weighted focal loss with
label smoothing to address class imbalance and reduce overconfident
predictions on ambiguous cases.

**Results:** On a held-out test split drawn from the merged dataset
(stratified, group-aware 80/10/10 partition), Retinal-SwinNet achieved an
overall Top-1 accuracy of {acc_str} with a macro-averaged F1-score of
{f1_str}. Grad-CAM overlays from the CNN branch combined with
token-saliency maps from the Swin branch provide per-case visual
explanations that can be inspected alongside each prediction.

**Clinical Significance:** By combining hybrid visual feature extraction
with visual explainability, Retinal-SwinNet is designed as a
research-oriented screening-support framework that enables case-level
inspection of model predictions rather than relying solely on
black-box classification. Reported results are in-distribution; external
validation on independent data is required before any clinical claim.
"""


def _preprocessing_section(cfg) -> str:
    canon = getattr(cfg, "canon_size", 0)
    cn = getattr(cfg, "color_norm", "none")
    cm = getattr(cfg, "clahe_mode", "none")

    text = r"""### A. Source-Invariant Preprocessing

Fundus photographs in the merged dataset originate from several public
sources that differ in resolution, camera, and colour cast. Left
untreated, such acquisition differences are correlated with the class
labels and a network can exploit them instead of pathology. Every image
therefore passes through the same deterministic pipeline.

**Step 1 - ROI cropping.** The circular fundus region is located with
Otsu thresholding and cropped; images without a dark border are left
unchanged.
"""
    step = 2
    if canon:
        text += (
            f"\n**Step {step} - Canonical resolution.** Each cropped image is resized "
            f"to {canon}$\\times${canon} pixels with area interpolation and only then "
            f"resized to the network input size ({cfg.image_size}$\\times${cfg.image_size}, bicubic), "
            "so that all classes share the same resolution and blur statistics.\n"
        )
        step += 1

    if cn == "ben_graham":
        sigma = cfg.graham_sigma_frac * (canon if canon else cfg.image_size)
        text += (
            f"\n**Step {step} - Colour and illumination normalisation.** The local "
            "average colour is subtracted (Ben Graham normalisation),\n\n"
            r"$$ I_{n} = 4\,I - 4\,(G_{\sigma} * I) + 128, \qquad \sigma \approx "
            + f"{sigma:.1f}"
            + r"\ \text{px} $$"
            "\n\nwhere $G_{\\sigma}$ is a Gaussian kernel, and pixels outside a "
            "circle of radius $0.9\\,r$ are set to mid-gray. This removes global "
            "colour cast and uneven illumination while retaining vessels, lesions, "
            "and optic-disc structure.\n"
        )
        step += 1
    elif cn == "gray_world":
        text += (
            f"\n**Step {step} - Colour normalisation.** Each colour channel is rescaled "
            "so that all channels share the same mean over retinal pixels "
            "(gray-world assumption).\n"
        )
        step += 1

    if cm == "lab":
        text += (
            f"\n**Step {step} - Contrast enhancement.** CLAHE is applied to the "
            f"lightness channel in LAB space (clip limit $\\tau={cfg.clahe_clip_limit}$, "
            f"tiles ${cfg.clahe_tile_grid_size[0]}\\times{cfg.clahe_tile_grid_size[1]}$), "
            "leaving the colour channels untouched.\n"
        )
        step += 1
    elif cm == "green":
        text += (
            f"\n**Step {step} - Contrast enhancement.** CLAHE is applied to the green "
            "channel, which is replicated across three channels.\n"
        )
        step += 1

    text += (
        f"\n**Step {step} - Augmentation (training only).** Random horizontal flips, "
        "rotations of up to $\\pm 20^{\\circ}$ (filled with the dataset mean colour), "
        "colour jitter, and occasional Gaussian blur. Inputs are normalised with "
        "per-channel mean and standard deviation computed on the training split only.\n"
    )
    return text


def generate_methodology(cfg) -> str:
    static = r"""## Proposed Methodology

@@PREPROC@@

### B. Cross-Attention Feature Fusion

Let $F_{CNN} \in \mathbb{R}^{H_c \times W_c \times C_c}$ be the spatial
feature map from the EfficientNet-B3 branch and
$F_{Swin} \in \mathbb{R}^{H_s \times W_s \times C_s}$ the token grid from
the Swin-Transformer branch.

Both representations are projected to a shared embedding dimension
$d$ using $1{\times}1$ convolutions and flattened into token sequences:

$$
T_{CNN} \in \mathbb{R}^{N_c \times d},
\qquad
T_{Swin} \in \mathbb{R}^{N_s \times d}
$$

Bidirectional multi-head cross-attention is then applied:

$$
\hat{T}_{CNN} =
\text{LN}\Big(
T_{CNN} +
\text{MHA}(Q=T_{CNN},K=T_{Swin},V=T_{Swin})
\Big)
$$

$$
\hat{T}_{Swin} =
\text{LN}\Big(
T_{Swin} +
\text{MHA}(Q=T_{Swin},K=T_{CNN},V=T_{CNN})
\Big)
$$

The attended sequences are globally average-pooled and concatenated:

$$
F_{Fused} =
\left[
\text{GAP}(\hat{T}_{CNN})
\Vert
\text{GAP}(\hat{T}_{Swin})
\right]
\in \mathbb{R}^{512}
$$

The fused representation is passed through the classifier:

Dropout(0.4)
$\rightarrow$ Linear(512, 128)
$\rightarrow$ ReLU
$\rightarrow$ Dropout(0.2)
$\rightarrow$ Linear(128, 4).

The four output classes are Glaucoma, Cataracts,
Diabetic Retinopathy, and Normal.

### C. Class-Weighted Focal Loss with Label Smoothing

To address class imbalance and reduce overconfident predictions on
ambiguous retinal images, class-weighted focal loss is combined with
label smoothing.

For four diagnostic classes:

$$
q'(k) =
(1-\epsilon)q(k) + \frac{\epsilon}{K},
\qquad K=4
$$

where $\epsilon=0.1$ is the label-smoothing factor.

The focal loss is defined as:

$$
\mathcal{L}_{focal}
=
-\alpha_y(1-p_y)^\gamma
\sum_{k=1}^{K}q'(k)\log p(k)
$$

where $p_y$ is the predicted probability of the ground-truth class,
$\alpha_y$ is the inverse-frequency class weight (computed on the
training split), and $\gamma=2.0$ is the focal-loss focusing parameter.

### D. Dataset Strategy and Evaluation Protocol

@@POOL@@ are merged into a single pool. The pool is partitioned
once, before any training, into training (80\%), validation (10\%), and
test (10\%) subsets using a stratified, group-aware split
(\texttt{StratifiedGroupKFold}). Near-duplicate images (perceptual-hash
Hamming distance $\leq @@HASHT@@$ of 256 bits, including horizontally flipped
copies) and images sharing a patient identifier are assigned to the same
group, so they never straddle subsets. Offline-augmented copies shipped
with the source datasets are excluded.

The validation subset is used for checkpoint selection (macro-F1) and
early stopping. The test subset is not used for training, validation,
hyperparameter tuning, or model selection, and is evaluated once with the
selected checkpoint.

**Limitation.** All three subsets are drawn from the same merged pool, so
the reported figures measure in-distribution performance and do not
establish generalisation to unseen acquisition sources. Patient
identifiers are only available for part of the images, so residual
patient-level overlap between subsets cannot be fully excluded.
"""
    hash_t = getattr(cfg, "split_hash_threshold", 12)
    return (
        static
        .replace("@@PREPROC@@", _preprocessing_section(cfg))
        .replace("@@HASHT@@", str(hash_t))
        .replace("@@POOL@@", _pool_desc(cfg))
    )


def generate_experimental_setup(cfg, report: Dict) -> str:
    per_class = report.get("per_class_metrics", {})
    auc = report.get("per_class_roc_auc", {})

    rows = []
    for name in cfg.class_names:
        m = per_class.get(name, {})
        a = auc.get(name, float("nan"))
        rows.append(
            f"| {name.replace('_', ' ')} "
            f"| {m.get('precision', float('nan')):.3f} "
            f"| {m.get('recall', float('nan')):.3f} "
            f"| {m.get('specificity', float('nan')):.3f} "
            f"| {m.get('f1_score', float('nan')):.3f} "
            f"| {a:.3f} |"
        )
    table_rows = "\n".join(rows) if rows else "| [fill in after training] | | | | | |"

    overall_acc = report.get("overall_test_accuracy", None)
    overall_acc_str = _fmt_pct(overall_acc) if overall_acc is not None else "[TEST_ACC]"

    meta = _split_meta(cfg)
    if meta:
        split_str = (
            f"{meta.get('n_train', '?')} training, {meta.get('n_val', '?')} validation, "
            f"and {meta.get('n_test', '?')} test images ({meta.get('n_images', '?')} in total)"
        )
    else:
        split_str = "80% training, 10% validation, and 10% test images"

    best_epoch = report.get("best_epoch", None)
    best_val_f1 = report.get("best_val_macro_f1", None)
    sel_str = ""
    if best_epoch is not None and best_val_f1 is not None:
        sel_str = (
            f" The selected checkpoint is from epoch {best_epoch} "
            f"(validation macro-F1 {best_val_f1:.3f})."
        )

    mode = getattr(cfg, "model_mode", "hybrid")

    return f"""## Experimental Setup

**Dataset split:** {_pool_desc(cfg)} are merged and split once into
{split_str} with a stratified, group-aware procedure (seed
{getattr(cfg, 'seed', 42)} for training; the split itself is stored as CSV
manifests for reproducibility).

**Classes:** Glaucoma, Cataracts, Diabetic Retinopathy, and Normal.

**Model variant:** `{mode}` with EfficientNet-B3 (CNN branch) and
{cfg.swin_backbone_name} (Transformer branch), both ImageNet-pretrained.

**Optimizer:** AdamW, differential learning rates
(head: {cfg.lr_head}, backbone: {cfg.lr_backbone}), weight decay
{cfg.weight_decay}. Scheduler: CosineAnnealingWarmRestarts
($T_0={cfg.scheduler_T0}$, $T_{{mult}}={cfg.scheduler_Tmult}$), batch size
{cfg.batch_size}.

**Loss:** Class-weighted focal loss ($\\gamma={cfg.focal_gamma}$) with
label smoothing ($\\epsilon={cfg.label_smoothing}$).

**Model selection:** Checkpoints are selected by validation macro-F1 with
early stopping (patience {cfg.early_stop_patience} epochs).{sel_str}

### Comparative Results Table

Overall Top-1 Test Accuracy: **{overall_acc_str}**

| Class | Precision | Recall (Sens.) | Specificity | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
{table_rows}

*Table: Per-class diagnostic performance of Retinal-SwinNet on the
held-out test split of the merged dataset (in-distribution). Report
mean and standard deviation over several training seeds (see
`run_seeds.py`) and add ablation results (`concat`, `cnn_only`,
`swin_only`) before submission.*
"""


def generate_ieee_sections(cfg, report: Dict = None) -> str:
    """
    Assemble the full IEEE paper draft.

    `report` is the dictionary returned by `metrics.full_evaluation_report`
    (optionally extended with best_epoch / best_val_macro_f1). If missing,
    placeholders are used so the function runs before training completes.
    """
    report = report or {}

    sections = [
        "# Retinal-SwinNet: A Hybrid CNN-Swin Transformer Architecture with "
        "Source-Invariant Preprocessing for Multi-Class Ocular Disease "
        "Diagnostics\n",
        generate_abstract(cfg, report),
        generate_methodology(cfg),
        generate_experimental_setup(cfg, report),
        "\n---\n"
        "*Draft generated automatically by `paper_generator.py`. "
        "Verify every numeric claim against `outputs/` before submission; "
        "add related work, limitations, and ethical/regulatory statements "
        "before IEEE submission. This system is a research prototype and "
        "not a certified diagnostic device.*",
    ]

    return "\n".join(sections)