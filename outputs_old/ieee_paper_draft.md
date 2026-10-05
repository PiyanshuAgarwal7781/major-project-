# Retinal-SwinNet: A Hybrid CNN-Swin Transformer Architecture with Adaptive CLAHE Preprocessing for Multi-Class Ocular Disease Diagnostics

## Abstract

**Objectives:** Automated multi-class ocular disease screening from color
fundus photography remains constrained by the trade-off between diagnostic
accuracy and clinical interpretability. This work investigates a
four-class retinal disease classification task involving Glaucoma,
Cataracts, Diabetic Retinopathy, and Normal retinal images, with emphasis
on cross-dataset generalization and interpretable predictions.

**Proposed Method:** We introduce Retinal-SwinNet, a hybrid architecture
that couples a pre-trained EfficientNet-B3 branch for local lesion-level
feature extraction with a pre-trained Swin-Transformer branch for global
structural context through shifted-window self-attention. A bidirectional
cross-attention fusion layer allows convolutional and transformer
representations to mutually query one another before classification.
Inputs are enhanced using a CLAHE-based preprocessing pipeline applied
to the extracted green channel, combined with circular fundus ROI
processing, prior to model ingestion. Training uses a class-weighted
focal loss with label smoothing to address class imbalance and reduce
overconfident predictions on ambiguous cases.

**Results:** On the independent held-out test dataset, Retinal-SwinNet
achieved an overall Top-1 accuracy of 31.25\% with a macro-averaged
F1-score of 0.208. Grad-CAM overlays from the CNN branch combined
with token-saliency maps from the Swin branch provide per-case visual
explanations highlighting diagnostically relevant retinal structures.

**Clinical Significance:** By combining hybrid visual feature extraction
with visual explainability, Retinal-SwinNet is designed as a
research-oriented screening-support framework that enables case-level
inspection of model predictions rather than relying solely on
black-box classification.

## Proposed Methodology

### A. Adaptive CLAHE Preprocessing

Given an RGB fundus image $I \in \mathbb{R}^{H \times W \times 3}$, we
extract the green channel $I_g = I[:,:,1]$, which provides strong vascular
and retinal structural contrast in fundus photography. Contrast Limited
Adaptive Histogram Equalization is applied locally over $8 \times 8$
tiles with a clip limit $\tau = 2.0$:

$$
I_g^{clahe}(x,y) =
\text{CLAHE}_{\tau=2.0,\,T=8\times8}\big(I_g(x,y)\big)
$$

The enhanced channel is broadcast across all three channels:

$$
I' =
[I_g^{clahe}, I_g^{clahe}, I_g^{clahe}]
$$

This preserves compatibility with ImageNet-pretrained backbones while
emphasizing retinal structural information.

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
$\alpha_y$ is the inverse-frequency class weight, and
$\gamma=2.0$ is the focal-loss focusing parameter.

### D. Dataset Strategy

Datasets A and B are combined to form the training pool. This combined
dataset is divided into training and validation subsets using a
stratified split.

Dataset C is maintained as a completely independent test dataset.
Images from Dataset C are not used during training, validation,
hyperparameter tuning, or model selection.

This design evaluates the ability of Retinal-SwinNet to generalize
across datasets rather than only measuring performance on images drawn
from the same source as the training data.

## Experimental Setup

**Dataset split:** Datasets A and B are combined to form the training
dataset. A 15% stratified validation split is created
from this combined training pool. Dataset C is reserved exclusively for
final independent testing.

**Classes:** Glaucoma, Cataracts, Diabetic Retinopathy, and Normal.

**Backbones:** EfficientNet-B3 (CNN branch), swin_t
(Transformer branch), both ImageNet-pretrained.

**Optimizer:** AdamW, differential learning rates
(head: 0.0001, backbone: 1e-05), weight decay
0.0001. Scheduler: CosineAnnealingWarmRestarts
($T_0=10$, $T_{mult}=2$).

**Loss:** Class-weighted focal loss ($\gamma=2.0$) with
label smoothing ($\epsilon=0.1$).

### Comparative Results Table

Overall Top-1 Independent Test Accuracy: **31.25\%**

| Class | Precision | Recall (Sens.) | Specificity | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Glaucoma | 0.786 | 0.220 | 0.980 | 0.344 | 0.806 |
| Cataracts | 0.274 | 1.000 | 0.117 | 0.430 | 0.943 |
| Diabetic Retinopathy | 0.667 | 0.020 | 0.997 | 0.039 | 0.792 |
| Normal | 0.250 | 0.010 | 0.990 | 0.019 | 0.559 |

*Table: Per-class diagnostic performance of Retinal-SwinNet on the
completely independent test dataset (Dataset C). Comparative baseline
results should be added after the corresponding baseline experiments
have been conducted.*


---
*Draft generated automatically by `paper_generator.py`. Verify every numeric claim against `outputs/` before submission; add related work, limitations, and ethical/regulatory statements before IEEE submission. This system is a research prototype and not a certified diagnostic device.*