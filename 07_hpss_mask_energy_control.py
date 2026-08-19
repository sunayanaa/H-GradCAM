# Program: 07_hpss_mask_energy_control.py
# Version: 1.1
# Description:
#     Experiment 6 (Reviewer Response) — HPSS Mask Energy Control.
# 
#     Addresses Reviewer 1 and Reviewer 2 concern: R_H ≈ 0.48 may
#     reflect HPSS mask geometry rather than model attention.
# 
#     For each test sample computes two quantities:
#       (1) Raw CQT energy fraction in harmonic mask region (no saliency):
#               E_H_raw = sum(M_H * |X|) / sum(|X|)
#       (2) Saliency-weighted harmonic fraction (R_H from Experiment 3):
#               R_H = ||L_H||_1 / (||L_H||_1 + ||L_P||_1)
# 
#     If E_H_raw ≈ R_H across all genres, the mask geometry explains R_H
#     and no model-specific attention claim can be made.
#     If E_H_raw differs from R_H, the model's gradient attention
#     genuinely differs from the raw input energy structure.

#     Reports per-genre mean and std of both quantities, their difference
#     (Delta = R_H - E_H_raw), and a paired Wilcoxon signed-rank test
#     comparing R_H vs E_H_raw distributions.
# 
# Input:
#     - model_01_baseline_ls.pth    (PROJECT_DIR: /content/drive/MyDrive/paper/harmonic-GradCAM/)
#     - gtzan_cqt_cache.pkl         (PROJECT_DIR: /content/drive/MyDrive/paper/harmonic-GradCAM/)
#     - GTZAN datasets still sourced from Google Drive
# 
# Output (PROJECT_DIR + local):
#     - exp6_mask_energy_control.json    Per-genre E_H_raw, R_H, Delta
#     - fig_06_01_energy_vs_rh.png       Bar chart: E_H_raw vs R_H per genre
#     - table_06_control.json            Summary table for paper
# 
# GPU Required: Yes
# 
# Change Log:
#     v1.0 - Initial implementation (reviewer response).


# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scikit-learn matplotlib scipy tqdm -q

import sys
import os
import json
import pickle
import time
import shutil
from collections import defaultdict
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.stats import wilcoxon
import warnings
warnings.filterwarnings("ignore")

import torch.serialization
try:
    torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])
except AttributeError:
    try:
        torch.serialization.add_safe_globals([np._core.multiarray._reconstruct])
    except Exception:
        pass

# ============================================================================
# GPU Check
# ============================================================================
if not torch.cuda.is_available():
    print("[ERROR] GPU not detected.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")

# ============================================================================
# Mount Drive  (datasets only)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# PROJECT_DIR Configuration
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"
TIMEOUT_SECONDS = 60
MAX_RETRIES = 3

# ============================================================================
# Google Drive Helper Functions
# ============================================================================
def copy_to_project(local_filepath, remote_filename):
    """Copy a local file to PROJECT_DIR (Google Drive)."""
    project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    os.makedirs(os.path.dirname(project_filepath), exist_ok=True)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            shutil.copy2(local_filepath, project_filepath)
            return
        except Exception as e:
            print(f"[PROJECT_DIR] copy attempt {attempt}/{MAX_RETRIES} for "
                  f"{remote_filename} failed: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(5)


def copy_from_project(remote_filename, local_filepath, verbose=True, skip_if_exists=True):
    """Copy a file from PROJECT_DIR (Google Drive) to local path."""
    project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    if not os.path.isfile(project_filepath):
        print(f"[PROJECT_DIR] {remote_filename} not found in PROJECT_DIR")
        return False
    
    if skip_if_exists and os.path.exists(local_filepath):
        local_size = os.path.getsize(local_filepath)
        remote_size = os.path.getsize(project_filepath)
        if remote_size == local_size:
            print(f"[PROJECT_DIR] {local_filepath} already exists locally "
                  f"({local_size / 1e6:.1f} MB), skipping copy.")
            return True
        print(f"[PROJECT_DIR] Size mismatch ({local_size} vs {remote_size}) "
              f"— re-copying.")
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            os.makedirs(os.path.dirname(local_filepath), exist_ok=True)
            total_size = os.path.getsize(project_filepath)
            
            with open(local_filepath, "wb") as f, tqdm(
                total=total_size, unit="B", unit_scale=True,
                unit_divisor=1024,
                desc=f"[PROJECT_DIR] {remote_filename}", disable=not verbose,
            ) as pbar:
                with open(project_filepath, "rb") as src:
                    while True:
                        chunk = src.read(8192)
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))
            return True
        except Exception as e:
            print(f"[PROJECT_DIR] download attempt {attempt}/{MAX_RETRIES} for "
                  f"{remote_filename} failed: {e}")
            if attempt == MAX_RETRIES:
                return False
            time.sleep(5)
    return False


def project_file_exists(remote_filename):
    """Check if a file exists in PROJECT_DIR (Google Drive)."""
    project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    return os.path.isfile(project_filepath)

# ============================================================================
# Local Paths
# ============================================================================
LOCAL_DIR    = "/content/exp07"
MODEL_LOCAL  = f"{LOCAL_DIR}/model_01_baseline_ls.pth"
CACHE_LOCAL  = f"{LOCAL_DIR}/gtzan_cqt_cache.pkl"
RESULTS_DIR  = f"{LOCAL_DIR}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# ============================================================================
# HPSS / Signal Processing Parameters  (identical to Experiments 1–5)
# ============================================================================
HPSS_MEDIAN_FREQ = 31
HPSS_MEDIAN_TIME = 31
HPSS_BETA        = 2.0
TEMPERATURE      = 3.0

# ============================================================================
# Model Definition  (identical to Experiments 1–5)
# ============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1    = nn.Conv2d(in_ch, out_ch, 3, stride, 1)
        self.bn1      = nn.BatchNorm2d(out_ch)
        self.conv2    = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.bn2      = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride),
                nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ShortChunkResNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1           = nn.Conv2d(1, 64, 3, 1, 1)
        self.bn1             = nn.BatchNorm2d(64)
        self.layer1          = self._make_layer(64,  64,  2, 1)
        self.layer2          = self._make_layer(64,  128, 2, 2)
        self.layer3          = self._make_layer(128, 256, 2, 2)
        self.layer4          = self._make_layer(256, 512, 2, 2)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc              = nn.Linear(512, n_classes)
        self.gradients       = None
        self.activations     = None
        self._register_hooks()

    def _make_layer(self, in_ch, out_ch, n, stride):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, n):
            layers.append(ResidualBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def _register_hooks(self):
        self.layer4.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o))
        self.layer4.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0]))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.global_avg_pool(x)
        return self.fc(x.view(x.size(0), -1))

# ============================================================================
# Signal Processing Utilities
# ============================================================================
def hpss_masks(cqt):
    H   = median_filter(cqt, size=(1, HPSS_MEDIAN_FREQ), mode='reflect')
    P   = median_filter(cqt, size=(HPSS_MEDIAN_TIME, 1), mode='reflect')
    M_H = H**HPSS_BETA / (H**HPSS_BETA + P**HPSS_BETA + 1e-8)
    M_P = 1.0 - M_H
    return M_H, M_P


def raw_energy_fraction(cqt, M_H):
    """
    E_H_raw = sum(M_H * |X|) / sum(|X|)
    Pure signal-processing quantity — no model involved.
    """
    denom = cqt.sum() + 1e-8
    return float((M_H * cqt).sum() / denom)


def _normalise(cam):
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(cam)


def _resize_to(sal, target):
    from scipy.ndimage import zoom as _zoom
    if sal.shape == target:
        return sal
    return _zoom(sal,
                 (target[0] / sal.shape[0], target[1] / sal.shape[1]),
                 order=1)


def compute_rh(model, cqt, label, device, M_H, M_P):
    """
    H-GradCAM Option A — identical to Experiment 2 v1.5.
    Returns R_H = ||L_H||_1 / (||L_H||_1 + ||L_P||_1).
    """
    model.zero_grad()
    x   = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    x.requires_grad_(True)
    out = model(x)
    out[0, label].backward()

    grads    = model.gradients[0]
    acts     = model.activations[0]
    weights  = grads.mean(dim=(1, 2))
    cam_base = F.relu(
        (weights[:, None, None] * acts).sum(0)
    ).cpu().detach().numpy()

    cam_full = _normalise(_resize_to(cam_base, cqt.shape))
    cam_h    = _normalise(cam_full * M_H)
    cam_p    = _normalise(cam_full * M_P)

    l1_h  = float(cam_h.sum())
    l1_p  = float(cam_p.sum())
    denom = l1_h + l1_p
    return l1_h / denom if denom > 1e-8 else 0.5


def predict(model, cqt, device):
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x) / TEMPERATURE, dim=1)
    return probs.argmax(dim=1).item()

# ============================================================================
# Stratified Test Split  (identical to Experiments 2–5)
# ============================================================================
def stratified_test_split(all_data, n_folds=10):
    buckets = defaultdict(list)
    for idx, (_, lbl) in enumerate(all_data):
        buckets[lbl].append(idx)
    test_idx = []
    for lbl in range(len(GENRES)):
        indices = buckets[lbl]
        n_test  = max(1, len(indices) // n_folds)
        test_idx.extend(indices[:n_test])
    test_data = [all_data[i] for i in sorted(test_idx)]
    counts = defaultdict(int)
    for _, lbl in test_data:
        counts[GENRES[lbl]] += 1
    print(f"[INFO] Stratified test set: {len(test_data)} samples")
    print("[INFO] Per-genre: " +
          "  ".join(f"{g}={counts[g]}" for g in GENRES))
    return test_data

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Program 07: HPSS Mask Energy Control")
    print("Reviewer response — mask geometry vs model attention")
    print("=" * 60)

    device = torch.device('cuda')

    # ---- Step 1: Download model from PROJECT_DIR ----
    print("\n[INFO] Copying model from PROJECT_DIR...")
    ok = copy_from_project("model_01_baseline_ls.pth", MODEL_LOCAL)
    if not ok:
        print("[ERROR] model_01_baseline_ls.pth not found in PROJECT_DIR.")
        print("        Copy it first from your previous experiment outputs.")
        sys.exit(1)

    model = ShortChunkResNet().to(device)
    ckpt  = torch.load(MODEL_LOCAL, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) \
        if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    print("[INFO] Model loaded successfully.")

    # ---- Step 2: Download CQT cache from PROJECT_DIR ----
    print("\n[INFO] Copying CQT cache from PROJECT_DIR...")
    ok = copy_from_project("gtzan_cqt_cache.pkl", CACHE_LOCAL)
    if not ok:
        print("[ERROR] gtzan_cqt_cache.pkl not found in PROJECT_DIR.")
        print("        Copy it first from your previous experiment outputs.")
        sys.exit(1)

    with open(CACHE_LOCAL, 'rb') as f:
        all_data = pickle.load(f)
    print(f"[INFO] Total segments in cache: {len(all_data)}")

    # ---- Step 3: Stratified test split ----
    print()
    test_data = stratified_test_split(all_data)

    # ---- Step 4: Compute E_H_raw and R_H per sample ----
    results   = defaultdict(lambda: {'e_h_raw': [], 'r_h': []})
    n_valid   = 0
    n_skipped = 0

    for cqt, label in tqdm(test_data, desc="Computing E_H_raw and R_H"):
        pred = predict(model, cqt, device)
        if pred != label:
            n_skipped += 1
            continue
        n_valid += 1

        M_H, M_P = hpss_masks(cqt)

        # E_H_raw: pure signal processing, no model
        e_raw = raw_energy_fraction(cqt, M_H)

        # R_H: gradient-weighted saliency fraction
        rh = compute_rh(model, cqt, label, device, M_H, M_P)

        results[GENRES[label]]['e_h_raw'].append(e_raw)
        results[GENRES[label]]['r_h'].append(rh)

    print(f"\n[INFO] Valid samples : {n_valid}")
    print(f"[INFO] Skipped       : {n_skipped}")

    # ---- Step 5: Aggregate per genre ----
    print("\n" + "=" * 60)
    print("Per-Genre Results: E_H_raw vs R_H")
    print("=" * 60)
    print(f"\n  {'Genre':<12} {'E_H_raw':>10} {'Std':>7} "
          f"{'R_H':>10} {'Std':>7} {'Delta':>9}  Interpretation")
    print("  " + "-" * 75)

    summary    = {}
    all_e_raw  = []
    all_rh_vals = []

    for g in GENRES:
        e_vals = results[g]['e_h_raw']
        r_vals = results[g]['r_h']
        if not e_vals:
            continue

        e_mean = float(np.mean(e_vals))
        e_std  = float(np.std(e_vals))
        r_mean = float(np.mean(r_vals))
        r_std  = float(np.std(r_vals))
        delta  = r_mean - e_mean

        if abs(delta) < 0.01:
            interp = "mask geometry"
        elif delta > 0.01:
            interp = "model attends MORE to harmonic than input energy"
        else:
            interp = "model attends LESS to harmonic than input energy"

        summary[g] = {
            'e_h_raw_mean': e_mean, 'e_h_raw_std': e_std,
            'r_h_mean':     r_mean, 'r_h_std':     r_std,
            'delta':        delta,  'n':            len(e_vals),
            'interpretation': interp,
        }
        all_e_raw.extend(e_vals)
        all_rh_vals.extend(r_vals)

        print(f"  {g:<12} {e_mean:>10.4f} {e_std:>7.4f} "
              f"{r_mean:>10.4f} {r_std:>7.4f} {delta:>+9.4f}  {interp}")

    # ---- Step 6: Global summary ----
    global_e     = float(np.mean(all_e_raw))
    global_rh    = float(np.mean(all_rh_vals))
    global_delta = global_rh - global_e
    print(f"\n  {'Global':<12} {global_e:>10.4f} {'':>7} "
          f"{global_rh:>10.4f} {'':>7} {global_delta:>+9.4f}")

    # ---- Step 7: Paired Wilcoxon signed-rank test ----
    stat, pval = wilcoxon(all_rh_vals, all_e_raw, alternative='two-sided')
    print(f"\n  Paired Wilcoxon signed-rank test (R_H vs E_H_raw):")
    print(f"    W = {stat:.1f},  p = {pval:.6f},  n = {len(all_rh_vals)}")

    if pval < 0.001:
        conclusion = ("R_H SIGNIFICANTLY differs from mask geometry "
                      "(p < 0.001) — finding reflects model attention, "
                      "not input energy structure")
    elif pval < 0.05:
        conclusion = ("R_H significantly differs from mask geometry "
                      "(p < 0.05) — finding reflects model attention")
    else:
        conclusion = ("R_H is NOT significantly different from mask "
                      "geometry (p >= 0.05) — R_H likely reflects "
                      "input energy structure, not model attention")

    print(f"    Conclusion: {conclusion}")

    # ---- Step 8: Bar chart figure ----
    valid_genres = [g for g in GENRES if g in summary]
    e_means = [summary[g]['e_h_raw_mean'] for g in valid_genres]
    r_means = [summary[g]['r_h_mean']     for g in valid_genres]
    e_stds  = [summary[g]['e_h_raw_std']  for g in valid_genres]
    r_stds  = [summary[g]['r_h_std']      for g in valid_genres]
    labels  = [g.capitalize()             for g in valid_genres]

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width/2, e_means, width,
           yerr=e_stds, capsize=3,
           label=r'Raw CQT energy fraction $E_H^{\rm raw}$',
           color='#2166ac', alpha=0.85, error_kw={'linewidth': 1})
    ax.bar(x + width/2, r_means, width,
           yerr=r_stds, capsize=3,
           label=r'Saliency ratio $R_H$',
           color='#d6604d', alpha=0.85, error_kw={'linewidth': 1})
    ax.axhline(0.5, color='black', linestyle='--',
               linewidth=1.2, alpha=0.6, label='0.5 reference')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Fraction', fontsize=11)
    ax.set_title(
        r'HPSS Mask Energy Control: Raw CQT Energy $E_H^{\rm raw}$ vs '
        r'Saliency-Weighted $R_H$' + '\n'
        f'Paired Wilcoxon W={stat:.0f}, p={pval:.4f}  '
        f'(n={len(all_rh_vals)} samples)',
        fontsize=11
    )
    ax.legend(fontsize=10)
    ax.set_ylim([0.30, 0.70])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    fig_path = os.path.join(RESULTS_DIR, 'fig_06_01_energy_vs_rh.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Figure saved locally: {fig_path}")

    # ---- Step 9: Save JSON outputs ----
    results_path = os.path.join(RESULTS_DIR, 'exp6_mask_energy_control.json')
    table_path   = os.path.join(RESULTS_DIR, 'table_06_control.json')

    full_output = {
        'n_valid':    n_valid,
        'n_skipped':  n_skipped,
        'global': {
            'e_h_raw_mean':  global_e,
            'r_h_mean':      global_rh,
            'delta':         global_delta,
        },
        'wilcoxon': {
            'W':          float(stat),
            'p_value':    float(pval),
            'n_samples':  len(all_rh_vals),
            'conclusion': conclusion,
        },
        'per_genre': summary,
    }

    with open(results_path, 'w') as f:
        json.dump(full_output, f, indent=2)

    table_out = {
        g: {k: v for k, v in summary[g].items()
            if k != 'interpretation'}
        for g in summary
    }
    with open(table_path, 'w') as f:
        json.dump(table_out, f, indent=2)

    print(f"[INFO] JSON results saved locally.")

    # ---- Step 10: Upload all outputs to PROJECT_DIR ----
    print("\n[INFO] Copying results to PROJECT_DIR...")
    copy_to_project(fig_path,      'fig_06_01_energy_vs_rh.png')
    copy_to_project(results_path,  'exp6_mask_energy_control.json')
    copy_to_project(table_path,    'table_06_control.json')

    # ---- Final Summary ----
    print("\n" + "=" * 60)
    print("Program 07 completed successfully!")
    print("=" * 60)
    print(f"\n  Global E_H_raw : {global_e:.4f}")
    print(f"  Global R_H     : {global_rh:.4f}")
    print(f"  Delta          : {global_delta:+.4f}")
    print(f"  Wilcoxon       : W={stat:.0f},  p={pval:.6f}")
    print(f"  Conclusion     : {conclusion}")
    print(f"\n  PROJECT_DIR outputs    : {PROJECT_DIR}")
    print(f"    fig_06_01_energy_vs_rh.png")
    print(f"    exp6_mask_energy_control.json")
    print(f"    table_06_control.json")


if __name__ == "__main__":
    main()