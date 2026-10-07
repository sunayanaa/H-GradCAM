# Harmonic Grad-CAM: Structure-Aware Gradient Saliency for Music Genre Explanation
---

## Overview

This repository contains the complete experimental pipeline for the paper
*"Harmonic Grad-CAM: Structure-Aware Gradient Saliency for Music Genre Explanation"*.
Eleven Python scripts implement five original experiments (01–06), four
additional experiments (07–10), and one sanity-check experiment (11), reproducing all tables and figures
in the main manuscript and supplementary material

H-GradCAM decomposes a standard Grad-CAM base map — computed on a
Constant-Q Transform (CQT) backbone — into separate harmonic ($L_H^c$)
and percussive ($L_P^c$) saliency streams via HPSS masks applied at full
input resolution, without degrading attribution faithfulness.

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

## Storage Configuration

All computed outputs (models, caches, results, figures) are persisted to a
single Google Drive directory, `PROJECT_DIR`. Every script reads its inputs
from and writes its outputs to this same location, so one path constant is
all that needs to be reconfigured to reproduce the pipeline under your own
Google Drive account. Raw dataset files are also sourced from Google Drive.

PROJECT_DIR (all scripts):
```
/content/drive/MyDrive/paper/harmonic-GradCAM/
```

Cached features (.pkl) and trained models (.pth) are written to
PROJECT_DIR after first computation and reloaded on subsequent runs, so
sessions can be interrupted and resumed without recomputing expensive
features.

Google Drive dataset paths:
```
MyDrive/datasets/GTZAN.zip
MyDrive/datasets/FMA-small.zip
MyDrive/datasets/fma_metadata.zip
MyDrive/datasets/Ballroom/data1.tar.gz
```

---

## Execution Order

Scripts must be run in the order listed. Each script depends on outputs
from previous scripts. Programs 07-10 are additional experiments
and require outputs from 01-06 to be present in PROJECT_DIR.

```
01_baseline_classification.py   ->  model_01_baseline_ls.pth
                                     gtzan_cqt_cache.pkl

02_mel_baseline.py              ->  model_01_baseline_mel.pth
                                     gtzan_mel_cache.pkl

03_exp2_faithfulness.py         ->  exp2_faithfulness_results.json
                                     fig_03_01_dauc_iauc_curves.png

04_exp3_harmonic_dominance.py   ->  exp3_rh_results.json
                                     fig_03_02_rh_boxplot.png

05_exp4_ablation.py             ->  exp4_ablation_results.json
                                     fig_04_01_ablation_bar.png

06_exp5_generalisation.py       ->  exp5_generalisation_summary.json
                                     fig_05_01_generalisation_bar.png

07_hpss_mask_energy_control.py  ->  exp6_mask_energy_control.json
                                     fig_06_01_energy_vs_rh.png

08_qualitative_saliency_maps.py ->  fig_07_01_saliency_maps.png
                                     exp7_track_metadata.json

09_tost_equivalence_test.py     ->  exp8_tost_results.json
                                     fig_08_01_tost_plot.png

10_lambda_sweep.py              ->  exp9_lambda_sweep.json
                                     fig_09_01_lambda_sweep.png

11_sanity_check_cascading_randomisation.py -> exp10_cascading_randomisation.json
                                              fig_10_01_rh_decay.png
                                              fig_10_02_map_similarity.png
```

---

## Script Descriptions

### `01_baseline_classification.py` — Experiment 1 (CQT Baseline)
**Version 1.4**

Trains a Short-chunk ResNet on GTZAN using CQT input with label smoothing
(epsilon = 0.1). Implements 10-fold cross-validation with epoch-level
checkpointing and Google Drive-based resume capability.

| | |
|---|---|
| **Input** | GTZAN.zip from Google Drive |
| **Output** | model_01_baseline_ls.pth, gtzan_cqt_cache.pkl, metrics JSON, 3 figures |
| **Key result** | 97.36% +/- 0.68% accuracy, macro F1 0.9736 (Table 1 in paper) |
| **GPU time** | ~8 hours (10 folds x 50 epochs) |

Note: Label smoothing (epsilon = 0.1) is essential. Without it, logit ranges
of 17-24 units cause softmax saturation, rendering Grad-CAM gradients
uninformative. See Supplementary S2 for the temperature scaling calibration.

---

### `02_mel_baseline.py` — Experiment 1 (Mel Baseline) + Ablation Variant A
**Version 1.2**

Trains the same Short-chunk ResNet on GTZAN using Mel spectrogram input.
Produces the Mel baseline row in Table 1 and the Ablation Variant A model
consumed by 05_exp4_ablation.py.

| | |
|---|---|
| **Input** | GTZAN.zip from Google Drive |
| **Output** | model_01_baseline_mel.pth, gtzan_mel_cache.pkl, metrics JSON, 3 figures |
| **Key result** | 96.23% +/- 0.59% accuracy, macro F1 0.9624 (Table 1 in paper) |
| **GPU time** | ~8 hours (10 folds x 50 epochs) |

Important: model_01_baseline_mel.pth is the canonical filename expected
by 05_exp4_ablation.py. Do not rename this file.

---

### `03_exp2_faithfulness.py` — Experiment 2 (Faithfulness Evaluation)
**Version 1.5**

Evaluates faithfulness of H-GradCAM, Grad-CAM, and Grad-CAM++ on GTZAN
using Deletion AUC (DAUC) and Insertion AUC (IAUC). Uses a mean-CQT
spectrogram baseline and temperature scaling (T = 3.0).

| | |
|---|---|
| **Input** | model_01_baseline_ls.pth, gtzan_cqt_cache.pkl (PROJECT_DIR) |
| **Output** | exp2_faithfulness_results.json, table_03_01_faithfulness.json, fig_03_01_dauc_iauc_curves.png |
| **Key result** | DAUC: Grad-CAM 0.2237, H-GradCAM 0.2235 — parity (Table 2) |
| **GPU time** | ~28 minutes |

H-GradCAM preserves Grad-CAM faithfulness while providing acoustically
structured decomposition. DAUC/IAUC parity is the intended result.

---

### `04_exp3_harmonic_dominance.py` — Experiment 3 (R_H Analysis)
**Version 1.0**

Computes the harmonic saliency ratio R_H for each correctly classified
test sample. Aggregates per genre and runs Mann-Whitney U test.

| | |
|---|---|
| **Input** | model_01_baseline_ls.pth, gtzan_cqt_cache.pkl (PROJECT_DIR) |
| **Output** | exp3_rh_results.json, table_03_02_rh_genre.json, fig_03_02_rh_boxplot.png |
| **Key result** | Counter-intuitive inverted pattern: harmonic-prior genres (classical R_H=0.341, jazz R_H=0.328) lower than percussive-prior (disco 0.536, metal 0.544). Global mean 0.4351 +/- 0.1244. Mann-Whitney U=38009, p<0.001. |
| **GPU time** | ~75 minutes |

---

### `05_exp4_ablation.py` — Experiment 4 (Ablation Study)
**Version 1.0**

Evaluates four ablation variants (A: Mel, B: CQT, C: CQT+HPSS,
D: H-GradCAM full) under the same DAUC/IAUC protocol as Experiment 2.

| | |
|---|---|
| **Input** | model_01_baseline_ls.pth, model_01_baseline_mel.pth, both caches (PROJECT_DIR) |
| **Output** | exp4_ablation_results.json, table_04_01_ablation.json, fig_04_01_ablation_bar.png |
| **Key result** | DAUC drop of 0.210 from Variant A to B; Variants B-D within 0.001 (Table 3) |
| **GPU time** | ~2 hours |

---

### `06_exp5_generalisation.py` — Experiment 5 (Generalisation Study)
**Version 1.0**

Trains dataset-specific backbones on FMA-Small (8 genres) and Ballroom
(8 dance styles), then evaluates H-GradCAM vs Grad-CAM faithfulness.

| | |
|---|---|
| **Input** | FMA-small.zip, fma_metadata.zip, Ballroom/data1.tar.gz (Drive) |
| **Output** | fma_cqt_cache.pkl, ballroom_cqt_cache.pkl, two models, exp5_generalisation_summary.json, fig_05_01_generalisation_bar.png |
| **Key result** | DAUC 0.22-0.25 across datasets; H-GradCAM/Grad-CAM gap <= 0.0003 (Table 4) |
| **GPU time** | ~4 hours total |

Ballroom: Rumba-American (7), Rumba-International (51), Rumba-Misc (40)
merged into single Rumba class (98 tracks) due to small per-class size.

---

### `07_hpss_mask_energy_control.py` —  Mask Energy Control
**Version 1.1**

To address a concern that R_H approximately 0.48 may reflect HPSS mask
geometry rather than model attention. For each test sample, computes the raw
CQT energy fraction in the harmonic mask region (E_H_raw) without any saliency
weighting, then compares to R_H from H-GradCAM. A paired Wilcoxon signed-rank
test determines whether R_H differs significantly from mask geometry.

Input (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
Output (PROJECT_DIR): exp6_mask_energy_control.json, fig_06_01_energy_vs_rh.png, table_06_control.json

Key result: W=140850, p<10^{-80} — R_H (unnormalised) significantly differs
from mask geometry baseline E_H_raw=0.396. Global R_H=0.435 vs E_H_raw=0.396.
GPU time: ~25 minutes. .

---

### `08_qualitative_saliency_maps.py` —  L_H and L_P Visualisation
**Version 1.0**

Generates side-by-side visualisations of the CQT spectrogram, harmonic
saliency map L_H, and percussive saliency map L_P for six representative
GTZAN tracks (two per acoustic category: harmonic-dominant, percussive-
dominant, mixed). Sample selection is deterministic: first correctly
classified test sample per genre from the stratified split.

Input (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
Output (PROJECT_DIR): fig_07_01_saliency_maps.png, exp7_track_metadata.json

Key result: Metal shows clearest percussive stream activation; classical
and jazz show distributed horizontal harmonic structure in L_H.
GPU time: ~10 minutes.

Figure not included in main paper due to 4-page limit.
Available in supplementary materials and at this repository.

---

### `09_tost_equivalence_test.py` —  TOST Equivalence Test
**Version 1.0**

A formal equivalence test and effect size
on the R_H genre group comparison. Runs Two One-Sided Tests (TOST) with
equivalence bound +/-0.05 comparing harmonically-prior genres
{blues, classical, country, jazz} against percussively-prior genres
{disco, hiphop, metal, rock}. Also reports Cohen's d and bootstrap 95% CI.

Input (PROJECT_DIR): exp6_mask_energy_control.json (output of Program 07)
Output (PROJECT_DIR): exp8_tost_results.json, fig_08_01_tost_plot.png

Key result: p_TOST<0.001, Cohen's d=-0.987 (medium-large),
90% CI=[-0.120,-0.094] within +/-0.15 bound. Groups differ significantly
in direction (harmonic-prior lower R_H) but are practically bounded.
GPU time: None — statistical analysis only.
Results reported  Discussion.

---

### `10_lambda_sweep.py` —  Lambda Sensitivity Sweep
**Version 1.0**

To justify the choice of lambda=0.5 in the joint map equation.
Computes H-GradCAM DAUC and IAUC for lambda in
{0.0, 0.25, 0.5, 0.75, 1.0} on the GTZAN stratified test set. A flat
curve across lambda values confirms the method is robust to this parameter.

Input (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
Output (PROJECT_DIR): exp9_lambda_sweep.json, fig_09_01_lambda_sweep.png

Key result: DAUC range=0.0014, IAUC range=0.0069 — both within one
standard deviation at every lambda value. lambda=0.5 is the symmetric
default and IAUC optimum.
GPU time: ~45 minutes (5 lambda values x 985 samples x 50 perturbation steps).

---

### `11_sanity_check_cascading_randomisation.py` — Experiment 10 (Sanity Check)
**Version 1.0**

Implements the cascading parameter randomisation sanity check of Adebayo et al.
(NeurIPS 2018). Starting from the trained Short-chunk ResNet, re-randomises
weights layer-by-layer from the output backward (fc → layer4 → layer3 →
layer2 → layer1 → conv1), recomputing R_H and map similarity at each depth
on all 985 correctly classified GTZAN test samples.

Input (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
Output (PROJECT_DIR): exp10_cascading_randomisation.json, fig_10_01_rh_decay.png,
              fig_10_02_map_similarity.png

Key result: Randomising fc reduces R_H from 0.435 to 0.375 (map similarity
rho=0.54). Randomising layer4 collapses all saliency maps to zero — L_H,
L_P, and R_H become undefined. Confirms H-GradCAM output is fully
weight-dependent; fixed HPSS/coherence structure produces no signal
without trained gradients. Sanity check PASSED.
GPU time: ~35 minutes.
Results reported in Table VII and Section III-C of main paper.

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
| Label smoothing | epsilon = 0.1 |
| Early stopping patience | 15 epochs |
| Max epochs | 50 |
| Perturbation steps | 50 |
| Temperature scaling | T = 3.0 |
| HPSS filter lengths | delta_k = delta_t = 31, beta = 2 |
| Coherence harmonics | N = 8, p in [12, 36] bins |
| Equivalence bound (TOST) | +/-0.15 |

---

## Datasets

| Dataset | Source | Tracks | Classes | Used in |
|---|---|---|---|---|
| GTZAN | https://zenodo.org/records/3534000 | 1,000 | 10 genres | Exp 1-4, 07-10 |
| FMA-Small | https://github.com/mdeff/fma | 8,000 | 8 genres | Exp 5 |
| Ballroom | https://mtg.upf.edu/ismir2004/contest/tempoContest | 698 | 8 dance styles | Exp 5 |


---

## Outputs and Paper Mapping

| Output file | Paper location |
|---|---|
| fig_03_01_dauc_iauc_curves.png | Supplementary Fig. S2 |
| fig_03_02_rh_boxplot.png | Main paper Fig. 1 |
| fig_04_01_ablation_bar.png | Supplementary Fig. S3 |
| fig_05_01_generalisation_bar.png | Supplementary Fig. S4 |
| fig_06_01_energy_vs_rh.png | Response to Reviewers (R2.2) |
| fig_07_01_saliency_maps.png | Response to Reviewers (R2.4) |
| fig_08_01_tost_plot.png | Response to Reviewers (R2.3) |
| fig_09_01_lambda_sweep.png | Response to Reviewers (R1.4) |
| exp2_faithfulness_results.json | Table 2 (faithfulness) |
| exp4_ablation_results.json | Table 3 (ablation) |
| exp5_generalisation_summary.json | Table 4 (generalisation) |
| exp6_mask_energy_control.json | Section III-C and Discussion (Wilcoxon W=140,850) |
| exp8_tost_results.json | Discussion (TOST p<0.001) |
| exp9_lambda_sweep.json | Discussion (lambda sweep) |
| exp10_cascading_randomisation.json | Table VII (sanity check, Section III-C) |
| fig_10_01_rh_decay.png | Section III-C (R_H decay figure) |
| fig_10_02_map_similarity.png | Section III-C (map similarity figure) |

---
