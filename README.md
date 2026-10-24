# Retinal-SwinNet

A hybrid CNN-Swin Transformer for four-class ocular disease classification from colour fundus images
(**Glaucoma, Cataracts, Diabetic Retinopathy, Normal**), with source-invariant preprocessing, a leakage-aware
evaluation protocol and multi-seed ablations. Built as a final-year ECE major project; a paper is in preparation.

> Research prototype. Not a certified diagnostic device.

## What this repository contains

- **Model** (`model.py`): EfficientNet-B3 (local features) and Swin-T (global context), fused by bidirectional
  multi-head cross-attention, then a small classifier head. Ablation variants selectable with `--model_mode`:
  `hybrid` (cross-attention), `concat` (no cross-attention), `cnn_only`, `swin_only`.
- **Source-invariant preprocessing** (`preprocessing.py`): Otsu fundus crop, canonical 224x224 resize,
  Ben Graham colour/illumination normalisation, then resize to 300x300. This stops the network from using
  image resolution or colour cast to recognise the *source dataset* instead of the disease.
- **Leakage-aware split** (`split_dataset.py`): stratified 80/10/10 split. Near-duplicate images
  (perceptual hash, including flipped copies, also across source datasets) and same-patient images are kept
  in the same split. Baked-in `aug_*` copies are excluded.
- **Training** (`train.py`): class-weighted focal loss (gamma 2) with label smoothing 0.1, AdamW with
  differential learning rates, cosine warm restarts, checkpoint selection and early stopping on
  **validation macro-F1**, auto-resume after interruption. The test split is used once, at the end.
- **Multi-seed experiments** (`run_seeds.py`) and **attention heatmaps** (`xai_gallery.py`).

## Two experiments

| | Experiment 1: A+B | Experiment 2: A+B+C |
|---|---|---|
| Data | merged datasets A and B (`data/train`, 8,861 images after removing 530 offline-augmented copies) | A+B plus a third Kaggle dataset (4,217 images), pooled in `data/splitsOfThree` (13,078 images) |
| Split (train / val / test) | 7,088 / 886 / 887 | 10,462 / 1,308 / 1,308 |
| Results folder | `outputs/`, `checkpoints/` | `outputs_three/`, `checkpoints_three/` |
| How to select | default | `$env:RETINA_DATASET = "three"` (PowerShell) |
| Git branch | `preprocessing-and-training-upgrades` | `three-dataset-experiment` |

The third dataset is `gunavenkatdoddi/eye-diseases-classification` on Kaggle. Its page lists IDRiD, Ocular Disease
Recognition and HRF among its sources, so some images may also appear in A or B. The split step detects and
groups such duplicates, and reports how many groups span both sources.

The two experiments have **different test sets** and their numbers must not be compared directly.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install kagglehub requests      # only needed to download the third dataset
```

A CUDA GPU is strongly recommended (about 5 minutes per epoch for the hybrid model on A+B).

## Run order

### Experiment 1 (A+B)

```powershell
python split_dataset.py                 # once; writes data/splits/{train,val,test}.csv
python compute_dataset_stats.py         # normalisation stats from the TRAIN split only
python train.py --run_name hybrid_seed42
python run_seeds.py --seeds 42 43 44 --modes hybrid concat cnn_only swin_only
python xai_gallery.py --run_name hybrid_seed42 --include_errors
```

### Experiment 2 (A+B+C)

```powershell
python download_3rd_dataset.py          # downloads to data/3rd_dataset
python build_three_dataset.py           # pools AB + 3rd dataset into data/splitsOfThree (AB__ / C__ prefixes)
$env:RETINA_DATASET = "three"           # repeat in every new terminal
python split_dataset.py
python compute_dataset_stats.py
python run_seeds.py --seeds 42 43 44 --modes hybrid concat cnn_only swin_only
```

Notes:
- `split_dataset.py` refuses to overwrite existing splits unless you pass `--force`. Re-splitting changes the
  test set, so only do it deliberately. The split CSVs are committed so the exact test set is reproducible.
- Interrupted runs resume from their last saved epoch when you repeat the same command; finished runs are skipped.
- `run_seeds.py --seeds` takes space-separated numbers (`42 43 44`), not commas.
- Do not run `prepare_test.py`: it is a legacy script that deletes `data/test`.

## Results

All numbers are test-split means over 3 training seeds (42, 43, 44) on one fixed split, copied from
`outputs/seed_summary.md` and `outputs_three/seed_summary.md`.

### Experiment 1: A+B (887 test images)

| Model | Accuracy (%) | Macro-F1 |
|---|---|---|
| Hybrid (cross-attention) | 82.11 +/- 0.34 | 0.849 +/- 0.003 |
| Concat (no cross-attention) | 81.17 +/- 0.98 | 0.841 +/- 0.009 |
| Swin only | 81.10 +/- 0.73 | 0.839 +/- 0.006 |
| CNN only | 79.86 +/- 0.52 | 0.827 +/- 0.004 |

Per-class F1: hybrid 0.788 / 0.989 / 0.810 / 0.810, concat 0.765 / 0.991 / 0.810 / 0.798,
CNN only 0.771 / 0.971 / 0.776 / 0.791, Swin only 0.759 / 0.989 / 0.813 / 0.797
(Glaucoma / Cataracts / DR / Normal).

Two extra seeds (45, 46) were run for hybrid, concat and Swin only: 81.94 +/- 0.49, 81.42 +/- 0.89 and
81.31 +/- 0.99 % accuracy over five seeds.

### Experiment 2: A+B+C (1,308 test images)

| Model | Accuracy (%) | Macro-F1 |
|---|---|---|
| Swin only | 85.50 +/- 1.11 | 0.869 +/- 0.010 |
| Hybrid (cross-attention) | 83.92 +/- 0.64 | 0.856 +/- 0.009 |
| Concat (no cross-attention) | 83.82 +/- 1.24 | 0.858 +/- 0.011 |
| CNN only | 80.48 +/- 0.84 | 0.823 +/- 0.010 |

Per-class F1 (Glaucoma / Cataracts / DR / Normal): Swin only 0.836 / 0.960 / 0.844 / 0.835,
hybrid 0.838 / 0.950 / 0.821 / 0.814, concat 0.846 / 0.963 / 0.817 / 0.806, CNN only 0.800 / 0.935 / 0.781 / 0.777.

### What the results support

- Models with a Swin branch clearly beat the CNN-only model in both experiments.
- Hybrid, concat and Swin only are statistically close. The hybrid was slightly ahead in Experiment 1 and
  Swin only was ahead in Experiment 2; neither difference is significant with 3 seeds. The cross-attention
  hybrid therefore has no demonstrated advantage over Swin only, at about 36% more compute per epoch.
- Cataract F1 fell from about 0.99 (Experiment 1) to about 0.95 (Experiment 2) once all classes came from mixed
  sources, which is consistent with the earlier near-perfect Cataract score being partly a source effect.

## Limitations

- All test sets are drawn from the same pooled data as the training data (in-distribution). Generalisation to
  unseen acquisition sources is not established.
- Patient identifiers were only available for part of the images, so some patient-level overlap between splits
  cannot be fully excluded.
- Diabetic Retinopathy recall is the weakest point (roughly one in five DR cases is predicted as Normal in Experiment 1).
- Three seeds per model; differences of about one point are within seed noise.
- Dataset A and B are merged under one source tag (`AB`); per-dataset results are not available for them.

## Repository layout

```
config.py                  all settings; RETINA_DATASET switches between the two experiments
dataset.py                 dataset classes (manifest-based loading)
preprocessing.py           source-invariant preprocessing and augmentation
split_dataset.py           leakage-aware stratified split -> CSV manifests
compute_dataset_stats.py   mean/std from the train split
model.py                   hybrid model and ablation variants
losses.py, metrics.py      loss and evaluation
checkpoint.py              checkpointing, resume, best-model selection
train.py                   training / evaluation
run_seeds.py               multi-seed runs and summary tables
xai.py, xai_gallery.py     attention heatmaps
paper_generator.py         draft text for the paper (verify every number against outputs/)
download_3rd_dataset.py    downloads the third dataset
build_three_dataset.py     pools AB + third dataset
data/                      images (not in git); data/splits and data/splitsOfThree/splits hold the split CSVs
outputs/, outputs_three/   per-run metrics (test_metrics.json) and summaries; checkpoints are not in git
```

## Notes for the paper

- Pretrained weights (EfficientNet-B3, Swin-T / Swin-B) load from `torchvision` (`*_Weights.DEFAULT`, ImageNet).
  The first run needs internet access to download them once; they are cached afterwards.
- `swin_t` is the default (faster, less VRAM). `--swin_variant swin_b` selects the larger Swin backbone; this
  has not been run yet and could be added as a further ablation.
- The ablation table (CNN only / Swin only / concat / hybrid) is done, see Results.
- Report measured numbers only. `paper_generator.py` fills in figures from the evaluation report, but verify every
  number against `outputs/seed_summary.md`, `outputs_three/seed_summary.md` and the per-run `test_metrics.json`.
- Still to add before submission: related work, dataset descriptions with sources and licences, the limitations
  above, and a clear statement that this is a research prototype and not a regulatory-cleared diagnostic device.

## Data sources and licences

- Datasets A and B: *add names, links and licences here.*
- Third dataset: https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification
  (compiled from IDRiD, Ocular Disease Recognition, HRF and others; check the licence on the Kaggle page).

Please cite the original source datasets when using this work.