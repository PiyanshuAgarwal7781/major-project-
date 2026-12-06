# Retinal-SwinNet: A Hybrid CNN-Swin Transformer Architecture with Source-Invariant Preprocessing for Multi-Class Ocular Disease Diagnostics

## Abstract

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
(adaptive circular ROI cropping, resizing to a canonical 224x224 resolution, and local-average colour subtraction (Ben Graham normalisation)). Training uses a class-weighted focal loss with
label smoothing to address class imbalance and reduce overconfident
predictions on ambiguous cases.

**Results:** On a held-out test split drawn from the merged dataset
(stratified, group-aware 80/10/10 partition), Retinal-SwinNet achieved an
overall Top-1 accuracy of 82.42\% with a macro-averaged F1-score of
0.847. Grad-CAM overlays from the CNN branch combined with
token-saliency maps from the Swin branch provide per-case visual
explanations that can be inspected alongside each prediction.

**Clinical Significance:** By combining hybrid visual feature extraction
with visual explainability, Retinal-SwinNet is designed as a
research-oriented screening-support framework that enables case-level
inspection of model predictions rather than relying solely on
black-box classification. Reported results are in-distribution; external
validation on independent data is required before any clinical claim.

## Proposed Methodology

### A. Source-Invariant Preprocessing

Fundus photographs in the merged dataset originate from several public
sources that differ in resolution, camera, and colour cast. Left
untreated, such acquisition differences are correlated with the class
labels and a network can exploit them instead of pathology. Every image
therefore passes through the same deterministic pipeline.

**Step 1 - ROI cropping.** The circular fundus region is located with
Otsu thresholding and cropped; images without a dark border are left
unchanged.

**Step 2 - Canonical resolution.** Each cropped image is resized to 224$\times$224 pixels with area interpolation and only then resized to the network input size (300$\times$300, bicubic), so that all classes share the same resolution and blur statistics.

**Step 3 - Colour and illumination normalisation.** The local average colour is subtracted (Ben Graham normalisation),

$$ I_{n} = 4\,I - 4\,(G_{\sigma} * I) + 128, \qquad \sigma \approx 4.5\ \text{px} $$

where $G_{\sigma}$ is a Gaussian kernel, and pixels outside a circle of radius $0.9\,r$ are set to mid-gray. This removes global colour cast and uneven illumination while retaining vessels, lesions, and optic-disc structure.

**Step 4 - Augmentation (training only).** Random horizontal flips, rotations of up to $\pm 20^{\circ}$ (filled with the dataset mean colour), colour jitter, and occasional Gaussian blur. Inputs are normalised with per-channel mean and standard deviation computed on the training split only.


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

Datasets A, B, and C are merged into a single pool. The pool is partitioned
once, before any training, into training (80\%), validation (10\%), and
test (10\%) subsets using a stratified, group-aware split
(\texttt{StratifiedGroupKFold}). Near-duplicate images (perceptual-hash
Hamming distance $\leq 12$ of 256 bits, including horizontally flipped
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

## Experimental Setup

**Dataset split:** Datasets A, B, and C are merged and split once into
10462 training, 1308 validation, and 1308 test images (13078 in total) with a stratified, group-aware procedure (seed
42 for training; the split itself is stored as CSV
manifests for reproducibility).

**Classes:** Glaucoma, Cataracts, Diabetic Retinopathy, and Normal.

**Model variant:** `convnext_tiny` with EfficientNet-B3 (CNN branch) and
swin_t (Transformer branch), both ImageNet-pretrained.

**Optimizer:** AdamW, differential learning rates
(head: 0.0001, backbone: 1e-05), weight decay
0.0001. Scheduler: CosineAnnealingWarmRestarts
($T_0=10$, $T_{mult}=2$), batch size
16.

**Loss:** Class-weighted focal loss ($\gamma=2.0$) with
label smoothing ($\epsilon=0.1$).

**Model selection:** Checkpoints are selected by validation macro-F1 with
early stopping (patience 10 epochs). The selected checkpoint is from epoch 19 (validation macro-F1 0.846).

### Comparative Results Table

Overall Top-1 Test Accuracy: **82.42\%**

| Class | Precision | Recall (Sens.) | Specificity | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Glaucoma | 0.857 | 0.807 | 0.969 | 0.831 | 0.971 |
| Cataracts | 0.956 | 0.978 | 0.993 | 0.967 | 0.999 |
| Diabetic Retinopathy | 0.843 | 0.763 | 0.939 | 0.801 | 0.951 |
| Normal | 0.753 | 0.825 | 0.837 | 0.788 | 0.918 |

*Table: Per-class diagnostic performance of Retinal-SwinNet on the
held-out test split of the merged dataset (in-distribution). Report
mean and standard deviation over several training seeds (see
`run_seeds.py`) and add ablation results (`concat`, `cnn_only`,
`swin_only`) before submission.*


---
*Draft generated automatically by `paper_generator.py`. Verify every numeric claim against `outputs/` before submission; add related work, limitations, and ethical/regulatory statements before IEEE submission. This system is a research prototype and not a certified diagnostic device.*