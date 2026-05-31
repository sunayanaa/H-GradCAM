# Harmonic Grad-CAM: Structure-Aware Gradient Saliency for Music Genre Explanation

**Submitted to IEEE Signal Processing Letters, 2026**  
By Sridharan Sankaran  (sridharan.sankaran@ieee.org)

---

## Overview

This repository contains the complete experimental pipeline for the paper
*"Harmonic Grad-CAM: Structure-Aware Gradient Saliency for Music Genre Explanation"*.
Six Python scripts implement five experiments, reproducing all tables and figures
in the main manuscript and supplementary material.

H-GradCAM decomposes a standard Grad-CAM base map — computed on a Constant-Q
Transform (CQT) backbone — into separate harmonic ($L_H^c$) and percussive
($L_P^c$) saliency streams via HPSS masks applied at full input resolution.

---

## Requirements

| Dependency | Version tested |
|---|---|
| Python | 3.12 |
| PyTorch | 2.6 |
| torchaudio | 2.6 |
| librosa | 0.10 |
| numpy | 1.26 |
| scikit-learn | 1.4 |
| matplotlib | 3.8 |
| seaborn | 0.13 |
| tqdm | 4.66 |
| pandas | 2.2 |
| scipy | 1.13 |

All scripts are designed to run on **Google Colab with a T4 GPU**.
Install dependencies with:

```bash
pip install torch torchaudio librosa numpy scikit-learn matplotlib seaborn tqdm pandas scipy
```

---

## Google Drive Setup

All scripts read inputs from and write outputs to **Google Drive**.
Mount your Drive at the start of each session. The following directory
structure is assumed:

```
MyDrive/
├── datasets/
│   ├── GTZAN.zip
│   ├── FMA-small.zip
│   ├── fma_metadata.zip
│   └── Ballroom/
│       ├── data1.tar.gz
│       └── data2.tar.gz
└── paper/harmonic-GradCAM/                  ← script outputs written here
    ├── model_01_baseline_ls.pth
    ├── model_01_baseline_mel.pth
    ├── gtzan_cqt_cache.pkl
    ├── gtzan_mel_cache.pkl
    ├── fma_cqt_cache.pkl
    ├── ballroom_cqt_cache.pkl
    └── ...
```

Cached features (`.pkl`) and trained models (`.pth`) are written to Drive
after first computation and reloaded on subsequent runs, so sessions can be
interrupted and resumed without recomputing expensive features.

---

## Execution Order

Scripts must be run in the order listed below. Each script depends on
outputs from previous scripts.

```
01_baseline_classification.py   →   model_01_baseline_ls.pth
                                     gtzan_cqt_cache.pkl

02_mel_baseline.py              →   model_01_baseline_mel.pth
                                     gtzan_mel_cache.pkl

03_exp2_faithfulness.py         →   exp2_faithfulness_results.json
                                     fig_03_01_dauc_iauc_curves.png

04_exp3_harmonic_dominance.py   →   exp3_rh_results.json
                                     fig_03_02_rh_boxplot.png  ← Fig. S3

05_exp4_ablation.py             →   exp4_ablation_results.json
                                     fig_04_01_ablation_bar.png  ← Fig. S4

06_exp5_generalisation.py       →   exp5_generalisation_summary.json
                                     fig_05_01_generalisation_bar.png  ← Fig. S5
```

---

## Script Descriptions

### `01_baseline_classification.py` — Experiment 1 (CQT Baseline)
**Version 1.4**

Trains a Short-chunk ResNet on GTZAN using CQT input with label smoothing
(`ε = 0.1`). Implements 10-fold cross-validation with epoch-level
checkpointing and Drive-based resume capability.

| | |
|---|---|
| **Input** | `GTZAN.zip` from Google Drive |
| **Output** | `model_01_baseline_ls.pth`, `gtzan_cqt_cache.pkl`, metrics JSON, 3 figures |
| **Key result** | 97.36% ± 0.68% accuracy, macro F1 0.9736 (Table 1 in paper) |
| **GPU time** | ~8 hours (10 folds × 50 epochs) |

> **Note:** Label smoothing (`ε = 0.1`) is essential. Without it, logit ranges
> of 17–24 units cause softmax saturation, rendering Grad-CAM gradients
> uninformative. See Supplementary S2 for the temperature scaling calibration
> that this enables.

---

### `02_mel_baseline.py` — Experiment 1 (Mel Baseline) + Ablation Variant A
**Version 1.2**

Trains the same Short-chunk ResNet on GTZAN using Mel spectrogram input.
Produces the Mel baseline row in Table 1 and the Ablation Variant A model
consumed by `05_exp4_ablation.py`.

| | |
|---|---|
| **Input** | `GTZAN.zip` from Google Drive |
| **Output** | `model_01_baseline_mel.pth`, `gtzan_mel_cache.pkl`, metrics JSON, 3 figures |
| **Key result** | 96.23% ± 0.59% accuracy, macro F1 0.9624 (Table 1 in paper) |
| **GPU time** | ~8 hours (10 folds × 50 epochs) |

> **Important:** `model_01_baseline_mel.pth` is the canonical filename expected
> by `05_exp4_ablation.py`. Do not rename this file.

---

### `03_exp2_faithfulness.py` — Experiment 2 (Faithfulness Evaluation)
**Version 1.5**

Evaluates faithfulness of H-GradCAM, Grad-CAM, and Grad-CAM++ on GTZAN
using Deletion AUC (DAUC) and Insertion AUC (IAUC). Uses a mean-CQT
spectrogram baseline (not zero) to keep perturbed inputs in-distribution
for BatchNorm, and temperature scaling (T = 3.0) for calibrated softmax
outputs.

| | |
|---|---|
| **Input** | `model_01_baseline_ls.pth`, `gtzan_cqt_cache.pkl` |
| **Output** | `exp2_faithfulness_results.json`, `table_03_01_faithfulness.json`, `fig_03_01_dauc_iauc_curves.png` |
| **Key result** | DAUC: Grad-CAM 0.2237, H-GradCAM 0.2240 (Table 2 in paper) |
| **GPU time** | ~28 minutes (50 perturbation steps × 994 samples × 3 methods) |

> **Key design decisions:**
> - H-GradCAM uses Option A (input-space coherence masking). Coherence
>   weighting at feature-map resolution (~9×5) destroys harmonic structure;
>   upsampling to full CQT resolution (130×84) before applying HPSS masks
>   preserves the 84-bin frequency axis where partials are resolvable.
> - Stratified test split guarantees all 10 genres are represented (cache
>   is stored genre-sequentially; naive slicing returns only one genre).

---

### `04_exp3_harmonic_dominance.py` — Experiment 3 (R_H Analysis)
**Version 1.0**

Computes the harmonic saliency ratio R_H = ‖L_H‖₁ / (‖L_H‖₁ + ‖L_P‖₁)
for each correctly classified test sample. Aggregates per genre, runs a
Mann-Whitney U test comparing harmonically-prior vs percussively-prior
genre groups, and produces the box plot figure (Fig. S3 in supplementary).

| | |
|---|---|
| **Input** | `model_01_baseline_ls.pth`, `gtzan_cqt_cache.pkl` |
| **Output** | `exp3_rh_results.json`, `table_03_02_rh_genre.json`, `fig_03_02_rh_boxplot.png` |
| **Key result** | R_H ≈ 0.48 across all genres, Mann-Whitney p = 0.86 (Experiment 3 in paper) |
| **GPU time** | ~75 minutes |

> **Key finding:** The uniform R_H distribution (between-genre range < 0.02)
> reveals that the ResNet distributes gradient attention approximately equally
> across harmonic and percussive spectral regions regardless of genre —
> challenging the assumption that genre classifiers specialise acoustically.

---

### `05_exp4_ablation.py` — Experiment 4 (Ablation Study)
**Version 1.0**

Evaluates four ablation variants under the same DAUC/IAUC protocol as
Experiment 2, isolating the contribution of each H-GradCAM component:

| Variant | Configuration |
|---|---|
| A | Grad-CAM + Mel spectrogram (weakest baseline) |
| B | Grad-CAM + CQT |
| C | Grad-CAM + CQT + HPSS masking |
| D | H-GradCAM: CQT + HPSS + coherence map (proposed) |

| | |
|---|---|
| **Input** | `model_01_baseline_ls.pth`, `model_01_baseline_mel.pth`, `gtzan_cqt_cache.pkl`, `gtzan_mel_cache.pkl` |
| **Output** | `exp4_ablation_results.json`, `table_04_01_ablation.json`, `fig_04_01_ablation_bar.png` |
| **Key result** | DAUC drop of 0.210 from Variant A to B; Variants B–D within 0.001 (Table 3 in paper) |
| **GPU time** | ~2 hours (4 variants × 994 samples) |

> **Note on Mel cache:** If `gtzan_mel_cache.pkl` is not present on Drive,
> the script generates an approximation via filterbank mapping from the CQT
> cache (~5 minutes). For exact Mel features, ensure `02_mel_baseline.py`
> has been run first.

---

### `06_exp5_generalisation.py` — Experiment 5 (Generalisation Study)
**Version 1.0**

Trains dataset-specific Short-chunk ResNet backbones from scratch on
FMA-Small (8 genres) and Ballroom (8 dance styles), then evaluates
H-GradCAM vs Grad-CAM faithfulness on both. Includes fold-level and
epoch-level (every 10 epochs) Drive checkpointing for session disconnect
recovery.

| | |
|---|---|
| **Input** | `FMA-small.zip`, `fma_metadata.zip`, `Ballroom/data1.tar.gz` from Drive |
| **Output** | `fma_cqt_cache.pkl`, `ballroom_cqt_cache.pkl`, `model_fma_best.pth`, `model_ballroom_best.pth`, `exp5_generalisation_summary.json`, `fig_05_01_generalisation_bar.png` |
| **Key result** | DAUC clusters in 0.22–0.25 across all datasets; H-GradCAM/Grad-CAM gap ≤ 0.0003 (Table 4 in paper) |
| **GPU time** | ~4 hours total (FMA: ~3.5h, Ballroom: ~0.5h) |

> **Ballroom note:** Rumba-American (7 tracks), Rumba-International (51),
> and Rumba-Misc (40) are merged into a single Rumba class (98 tracks)
> due to insufficient per-class sample size for reliable fold evaluation.

---

## Key Hyperparameters

All experiments share the following configuration unless stated otherwise:

| Parameter | Value |
|---|---|
| CQT bins | 84 (12 bins/octave, f_min = 32.7 Hz) |
| Hop length | 512 samples |
| Segment duration | 3 seconds |
| Sample rate | 22,050 Hz |
| Batch size | 32 |
| Optimiser | Adam (lr = 1e-4, weight decay = 1e-5) |
| Label smoothing | ε = 0.1 |
| Early stopping patience | 15 epochs |
| Max epochs | 50 |
| Perturbation steps | 50 |
| Temperature scaling | T = 3.0 |
| HPSS filter lengths | Δk = Δt = 31, β = 2 |
| Coherence harmonics | N = 8, p ∈ [12, 36] bins |

---

## Datasets

| Dataset | Source | Tracks | Classes | Used in |
|---|---|---|---|---|
| GTZAN | https://zenodo.org/records/3534000 | 1,000 | 10 genres | Exp 1–4 |
| FMA-Small | https://github.com/mdeff/fma | 8,000 | 8 genres | Exp 5 |
| Ballroom | https://mtg.upf.edu/ismir2004/contest/tempoContest | 698 | 8 dance styles | Exp 5 |

Cached CQT features and trained model weights are available from the
author on request.

---

## Outputs and Paper Mapping

| Output file | Paper location |
|---|---|
| `fig_01_02_per_genre_f1.png` | Table 2 (per-genre F1) |
| `fig_03_01_dauc_iauc_curves.png` | Supplementary Fig. S2 |
| `fig_03_02_rh_boxplot.png` | Supplementary Fig. S1 |
| `fig_04_01_ablation_bar.png` | Supplementary Fig. S3 |
| `fig_05_01_generalisation_bar.png` | Supplementary Fig. S4 |
| `exp2_faithfulness_results.json` | Table 2 (faithfulness) |
| `exp4_ablation_results.json` | Table 3 (ablation) |
| `exp5_generalisation_summary.json` | Table 4 (generalisation) |

---

