# Program: 07_exp6_hpss_mask_energy_control.py
# Version: 1.2
# Description:
#     Experiment 6 — HPSS Mask Energy Control.
# 
#     R_H ≈ 0.48 may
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
#     - model_01_baseline_ls.pth    (Google Drive: PROJECT_DIR)
#     - gtzan_cqt_cache.pkl         (Google Drive: PROJECT_DIR)
#     - GTZAN datasets still sourced from Google Drive
# 
# Output (Google Drive: PROJECT_DIR):
#     - exp6_mask_energy_control.json    Per-genre E_H_raw, R_H, Delta
#     - fig_06_01_energy_vs_rh.png       Bar chart: E_H_raw vs R_H per genre
#     - table_06_control.json            Summary table for paper
# 
# GPU Required: Yes
# 
# Change Log:
#     v1.2 - compute_rh updated to use unnormalised masked products
#             with C(t,k) weighting, matching revised Program 04 v1.1.
#             R_H now consistent with updated Section II-D equations.
#     v1.1 - Updated to new FTP server (68.168.209.18).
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
# Mount Drive  (datasets + persistent storage)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# Google Drive Configuration
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"  # Persistent storage

# ============================================================================
# Google Drive Helper Functions
# ============================================================================
def ensure_project_dir():
    """Create PROJECT_DIR on Google Drive if it does not already exist."""
    os.makedirs(PROJECT_DIR, exist_ok=True)
    print(f"[Drive] Project directory confirmed: {PROJECT_DIR}")


def upload_to_drive(local_filepath, remote_filename):
    """Copy a local file to PROJECT_DIR on Google Drive."""
    dest = os.path.join(PROJECT_DIR, remote_filename)
    shutil.copy2(local_filepath, dest)


def download_from_drive(remote_filename, local_filepath,
                        verbose=True, skip_if_exists=True):
    """Copy a file from PROJECT_DIR on Google Drive to local disk.
    Skips the copy entirely if a local copy already exists AND its
    size matches the source's (a size mismatch means re-copy)."""
    src = os.path.join(PROJECT_DIR, remote_filename)

    if skip_if_exists and os.path.exists(local_filepath):
        if not os.path.exists(src):
            src_size = None
        else:
            src_size = os.path.getsize(src)
        local_size = os.path.getsize(local_filepath)
        if src_size is None or local_size == src_size:
            print(f"[Drive] {local_filepath} already exists locally "
                  f"({local_size / 1e6:.1f} MB), skipping copy.")
            return True
        print(f"[Drive] Size mismatch ({local_size} vs {src_size}) "
              f"— re-copying.")

    if not os.path.exists(src):
        print(f"[Drive] {remote_filename} not found in {PROJECT_DIR}")
        return False

    shutil.copy2(src, local_filepath)
    return True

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
    # Computes R_H using unnormalised masked products with C(t,k),
    # consistent with revised Program 04 v1.1 and Section II-D equations.
    from scipy.ndimage import median_filter as _mf
    # Coherence map (simplified — autocorrelation peak lag)
    log_mag = np.log1p(cqt)
    T, K    = cqt.shape
    C       = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        fr  = log_mag[t]; fm = fr.max() + 1e-8
        ac  = np.correlate(fr, fr, mode='full')[K-1:]
        lag = int(np.argmax(ac[12:36])) + 12
        for k in range(K):
            s = 0.0
            for n in range(1, 9):
                p = k + n * lag
                if p >= K: break
                s += fr[p] / fm
            C[t, k] = np.tanh(s)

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

    cam_full  = _normalise(_resize_to(cam_base, cqt.shape))
    # Unnormalised raw products — preserves relative magnitudes
    cam_h_raw = cam_full * C * M_H
    cam_p_raw = cam_full * (1.0 - C) * M_P

    l1_h  = float(cam_h_raw.sum())
    l1_p  = float(cam_p_raw.sum())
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

    # ---- Step 0: Ensure Drive project directory exists ----
    print("\n[INFO] Ensuring Drive project directory exists...")
    ensure_project_dir()

    # ---- Step 1: Download model from Drive ----
    print("\n[INFO] Downloading model from Drive...")
    ok = download_from_drive("model_01_baseline_ls.pth", MODEL_LOCAL)
    if not ok:
        print("[ERROR] model_01_baseline_ls.pth not found in PROJECT_DIR.")
        print("        Upload it first from your previous experiment outputs.")
        sys.exit(1)

    model = ShortChunkResNet().to(device)
    ckpt  = torch.load(MODEL_LOCAL, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) \
        if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    print("[INFO] Model loaded successfully.")

    # ---- Step 2: Download CQT cache from Drive ----
    print("\n[INFO] Downloading CQT cache from Drive...")
    ok = download_from_drive("gtzan_cqt_cache.pkl", CACHE_LOCAL)
    if not ok:
        print("[ERROR] gtzan_cqt_cache.pkl not found in PROJECT_DIR.")
        print("        Upload it first from your previous experiment outputs.")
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

    # ---- Step 10: Upload all outputs to Drive ----
    print("\n[INFO] Uploading results to Google Drive...")
    upload_to_drive(fig_path,      'fig_06_01_energy_vs_rh.png')
    upload_to_drive(results_path,  'exp6_mask_energy_control.json')
    upload_to_drive(table_path,    'table_06_control.json')

    # ---- Final Summary ----
    print("\n" + "=" * 60)
    print("Program 07 completed successfully!")
    print("=" * 60)
    print(f"\n  Global E_H_raw : {global_e:.4f}")
    print(f"  Global R_H     : {global_rh:.4f}")
    print(f"  Delta          : {global_delta:+.4f}")
    print(f"  Wilcoxon       : W={stat:.0f},  p={pval:.6f}")
    print(f"  Conclusion     : {conclusion}")
    print(f"\n  Google Drive outputs : {PROJECT_DIR}")
    print(f"    fig_06_01_energy_vs_rh.png")
    print(f"    exp6_mask_energy_control.json")
    print(f"    table_06_control.json")


if __name__ == "__main__":
    main()