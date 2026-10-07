# Program: 11_sanity_check_cascading_randomisation.py
# Version: 1.0
# Experiment 10 — Sanity Check: Cascading Weight Randomisation
#
# Implements the cascading parameter randomisation test of
# Adebayo et al., "Sanity Checks for Saliency Maps" (NeurIPS 2018).
#
# Starting from the trained Short-chunk ResNet, re-randomises weights
# layer-by-layer from the output backward:
#   Step 0: Trained model (baseline)
#   Step 1: fc randomised
#   Step 2: fc + layer4 randomised
#   Step 3: fc + layer4 + layer3 randomised
#   Step 4: fc + layer4 + layer3 + layer2 randomised
#   Step 5: fc + layer4 + layer3 + layer2 + layer1 randomised
#   Step 6: Fully randomised (all layers including conv1/bn1)
#
# At each step, recomputes L_full, L_H, L_P, and R_H on all 985
# correctly classified GTZAN test samples using the H-GradCAM
# pipeline from Program 04 v1.1.
#
# Reports:
#   (1) Mean R_H per randomisation depth vs mask-geometry baseline
#       E_H_raw = 0.3956 (from Program 07 v1.2)
#   (2) Spearman rank correlation between each randomised L_full
#       and the trained-model L_full (map similarity decay)
#   (3) Per-genre R_H at each depth (inverted pattern persistence)
#
# Key question: does R_H collapse toward E_H_raw as randomisation
# progresses? If yes: trained weights drive R_H (method is sound).
# If no: fixed HPSS/coherence structure dominates (limitation to report).
#
# Input  (Google Drive: PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
# Output (Google Drive: PROJECT_DIR): exp10_cascading_randomisation.json,
#                                     fig_10_01_rh_decay.png,
#                                     fig_10_02_map_similarity.png
#
# GPU Required: Yes
#
# Reference:
#   J. Adebayo et al., "Sanity Checks for Saliency Maps,"
#   NeurIPS 2018.
#
# Change Log:
#   v1.0 - Initial implementation.

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scipy matplotlib tqdm -q

import sys
import os
import json
import pickle
import copy
import time
import shutil
from collections import defaultdict
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, zoom
from scipy.stats import spearmanr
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
# Mount Drive  (persistent storage)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# Google Drive Configuration
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"  # Persistent storage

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
                  f"({local_size/1e6:.1f} MB), skipping.")
            return True
        print(f"[Drive] Size mismatch — re-copying.")

    if not os.path.exists(src):
        print(f"[Drive] {remote_filename} not found in {PROJECT_DIR}")
        return False

    shutil.copy2(src, local_filepath)
    return True

# ============================================================================
# Local Paths
# ============================================================================
LOCAL_DIR    = "/content/exp11"
MODEL_LOCAL  = f"{LOCAL_DIR}/model_01_baseline_ls.pth"
CACHE_LOCAL  = f"{LOCAL_DIR}/gtzan_cqt_cache.pkl"
RESULTS_DIR  = f"{LOCAL_DIR}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Mask-geometry baseline from Program 07 v1.2 (E_H_raw global mean)
E_H_RAW_BASELINE = 0.3956

# Temperature for confidence computation
TEMPERATURE = 3.0

# HPSS parameters — identical to Programs 04/07
HPSS_MEDIAN_FREQ = 31
HPSS_MEDIAN_TIME = 31
HPSS_BETA        = 2.0

# Coherence parameters — identical to Programs 04/07
AC_LAG_MIN  = 12
AC_LAG_MAX  = 36
N_HARMONICS = 8

# ============================================================================
# Model Definition — identical to all previous experiments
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
        self.fc              = nn.Linear(512, 10)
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
# Randomisation Utilities
# ============================================================================
# Layer groups in forward order — randomise in reverse (output → input)
LAYER_GROUPS = [
    ('fc',     ['fc']),
    ('layer4', ['layer4']),
    ('layer3', ['layer3']),
    ('layer2', ['layer2']),
    ('layer1', ['layer1']),
    ('conv1',  ['conv1', 'bn1']),
]

def randomise_layers(model, layer_names, device, seed=None):
    # Deepcopy fails with active gradient hooks — detach hooks first,
    # copy state dict instead, then re-register hooks on a fresh model.
    new_model = ShortChunkResNet().to(device)
    new_model.load_state_dict(
        copy.deepcopy(model.state_dict()))
    if seed is not None:
        torch.manual_seed(seed)
    for name, module in new_model.named_modules():
        # Check if this module belongs to any of the target layer names
        top = name.split('.')[0] if '.' in name else name
        if top in layer_names or name in layer_names:
            for param in module.parameters(recurse=False):
                if param.dim() >= 2:
                    nn.init.kaiming_normal_(param)
                else:
                    nn.init.zeros_(param)
    return new_model.to(device)

# ============================================================================
# Signal Processing — identical to Programs 04/07
# ============================================================================
def hpss_masks(cqt):
    H   = median_filter(cqt, size=(1, HPSS_MEDIAN_FREQ), mode='reflect')
    P   = median_filter(cqt, size=(HPSS_MEDIAN_TIME, 1), mode='reflect')
    M_H = H**HPSS_BETA / (H**HPSS_BETA + P**HPSS_BETA + 1e-8)
    return M_H, 1.0 - M_H

def compute_coherence(cqt):
    T, K = cqt.shape
    C    = np.zeros((T, K), dtype=np.float32)
    log  = np.log1p(cqt)
    for t in range(T):
        fr  = log[t]; fm = fr.max() + 1e-8
        ac  = np.correlate(fr, fr, mode='full')[K-1:]
        lag = int(np.argmax(ac[AC_LAG_MIN:AC_LAG_MAX])) + AC_LAG_MIN
        for k in range(K):
            s = 0.0
            for n in range(1, N_HARMONICS + 1):
                p = k + n * lag
                if p >= K: break
                s += fr[p] / fm
            C[t, k] = np.tanh(s)
    return C

def _normalise(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(x)

def _resize_to(sal, target):
    if sal.shape == target:
        return sal
    return zoom(sal,
                (target[0]/sal.shape[0], target[1]/sal.shape[1]),
                order=1)

# ============================================================================
# H-GradCAM — returns L_full (unnormalised after resize) for map similarity
# and cam_h_raw, cam_p_raw for R_H computation
# ============================================================================
def compute_hgradcam(model, cqt, label, device, M_H, M_P, C):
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
    cam_h_raw = cam_full * C * M_H
    cam_p_raw = cam_full * (1.0 - C) * M_P
    return cam_full, cam_h_raw, cam_p_raw

def compute_rh(cam_h_raw, cam_p_raw):
    l1_h  = float(cam_h_raw.sum())
    l1_p  = float(cam_p_raw.sum())
    denom = l1_h + l1_p
    if denom < 1e-8:
        return float('nan')   # degenerate: gradient collapsed
    return l1_h / denom

def predict(model, cqt, device):
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x) / TEMPERATURE, dim=1)
    return probs.argmax(dim=1).item()

# ============================================================================
# Stratified Test Split — identical to all previous experiments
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
    return [all_data[i] for i in sorted(test_idx)]

# ============================================================================
# Evaluate one randomisation step
# ============================================================================
def evaluate_step(model, test_data, device, reference_maps=None):
    # Returns: mean_rh, per_genre_rh, map_correlations (vs reference_maps)
    rh_vals     = []
    genre_rh    = defaultdict(list)
    map_corrs   = []

    for idx, (cqt, label) in enumerate(test_data):
        if predict(model, cqt, device) != label:
            continue
        M_H, M_P = hpss_masks(cqt)
        C         = compute_coherence(cqt)
        cam_full, cam_h_raw, cam_p_raw = compute_hgradcam(
            model, cqt, label, device, M_H, M_P, C)
        rh = compute_rh(cam_h_raw, cam_p_raw)
        rh_vals.append(rh)
        genre_rh[GENRES[label]].append(rh)

        # Map similarity vs trained model reference
        if reference_maps is not None and idx < len(reference_maps):
            ref = reference_maps[idx]
            if ref is not None and cam_full.shape == ref.shape:
                corr, _ = spearmanr(cam_full.ravel(), ref.ravel())
                map_corrs.append(float(corr))

    rh_clean   = [r for r in rh_vals if not np.isnan(r)]
    mean_rh    = float(np.mean(rh_clean)) if rh_clean else float('nan')
    n_degenerate = len(rh_vals) - len(rh_clean)
    if n_degenerate > 0:
        print(f"    [INFO] {n_degenerate} degenerate samples (gradient collapsed) excluded from mean R_H.")
    genre_means = {g: float(np.mean(v)) for g, v in genre_rh.items()}
    mean_corr   = float(np.mean(map_corrs)) if map_corrs else None

    return mean_rh, genre_means, mean_corr, rh_vals

# ============================================================================
# Figures
# ============================================================================
def plot_rh_decay(step_labels, mean_rhs, baseline, fig_path):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(step_labels))
    ax.plot(x, mean_rhs, marker='o', color='#2166ac',
            linewidth=2, markersize=7, label='Mean $R_H$')
    ax.axhline(baseline, color='#d6604d', linestyle='--',
               linewidth=1.5,
               label=f'Mask-geometry baseline $E_H^{{\\rm raw}}={baseline:.4f}$')
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Mean $R_H$', fontsize=11)
    ax.set_title('Cascading Weight Randomisation: $R_H$ Decay\n'
                 '(collapse toward mask-geometry baseline validates '
                 'weight-dependence)', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] R_H decay figure saved: {fig_path}")

def plot_map_similarity(step_labels, mean_corrs, fig_path):
    # Skip Step 0 (reference vs itself = 1.0 by definition)
    x      = np.arange(1, len(step_labels))
    corrs  = mean_corrs[1:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, corrs, marker='s', color='#636363',
            linewidth=2, markersize=7)
    ax.axhline(0.0, color='black', linestyle=':', linewidth=1, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels[1:], fontsize=9,
                       rotation=15, ha='right')
    ax.set_ylabel('Spearman $\\rho$ vs trained model', fontsize=11)
    ax.set_title('Cascading Weight Randomisation: Map Similarity Decay\n'
                 '(Spearman $\\rho$ between $L^c_{\\rm full}$ of randomised '
                 'vs trained model)', fontsize=10)
    ax.set_ylim([-0.1, 1.05])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Map similarity figure saved: {fig_path}")

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Program 11: Sanity Check — Cascading Weight Randomisation")
    print("Reference: Adebayo et al., NeurIPS 2018")
    print("=" * 60)

    device = torch.device('cuda')
    np.random.seed(42)
    torch.manual_seed(42)

    # ---- Ensure Drive project directory exists ----
    ensure_project_dir()

    # ---- Download inputs ----
    print("\n[INFO] Downloading model from Drive...")
    if not download_from_drive("model_01_baseline_ls.pth", MODEL_LOCAL):
        print("[ERROR] Model not found in PROJECT_DIR."); sys.exit(1)

    trained_model = ShortChunkResNet().to(device)
    ckpt  = torch.load(MODEL_LOCAL, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) \
        if isinstance(ckpt, dict) else ckpt
    trained_model.load_state_dict(state)
    trained_model.eval()
    print("[INFO] Trained model loaded.")

    print("\n[INFO] Downloading CQT cache from Drive...")
    if not download_from_drive("gtzan_cqt_cache.pkl", CACHE_LOCAL):
        print("[ERROR] Cache not found in PROJECT_DIR."); sys.exit(1)
    with open(CACHE_LOCAL, 'rb') as f:
        all_data = pickle.load(f)

    test_data = stratified_test_split(all_data)
    print(f"[INFO] Test set: {len(test_data)} samples")

    # ---- Step 0: trained model — collect reference maps ----
    print("\n[INFO] Step 0: Trained model (collecting reference maps)...")
    ref_maps  = []
    ref_valid = []   # indices of correctly classified samples

    for idx, (cqt, label) in enumerate(tqdm(test_data,
                                             desc="Step 0")):
        if predict(trained_model, cqt, device) != label:
            ref_maps.append(None)
            continue
        M_H, M_P = hpss_masks(cqt)
        C         = compute_coherence(cqt)
        cam_full, cam_h_raw, cam_p_raw = compute_hgradcam(
            trained_model, cqt, label, device, M_H, M_P, C)
        ref_maps.append(cam_full)
        ref_valid.append(idx)

    mean_rh_0, genre_rh_0, _, rh_vals_0 = evaluate_step(
        trained_model, test_data, device, reference_maps=None)
    print(f"  Mean R_H (trained): {mean_rh_0:.4f}  "
          f"(mask-geometry baseline: {E_H_RAW_BASELINE:.4f})")

    # ---- Cascading randomisation steps ----
    results     = {}
    step_labels = ['Trained']
    mean_rhs    = [mean_rh_0]
    mean_corrs  = [1.0]   # self-similarity = 1
    genre_rhs   = [genre_rh_0]

    # Accumulate randomised layers
    randomised_so_far = []

    for step_idx, (group_name, layer_names) in enumerate(LAYER_GROUPS):
        randomised_so_far.extend(layer_names)
        label_str = f'+rand({group_name})'
        print(f"\n[INFO] Step {step_idx+1}: randomising "
              f"{randomised_so_far}...")

        rand_model = randomise_layers(
            trained_model, randomised_so_far, device, seed=42)
        rand_model.eval()

        mean_rh, genre_rh, mean_corr, _ = evaluate_step(
            rand_model, test_data, device, reference_maps=ref_maps)

        step_labels.append(label_str)
        mean_rhs.append(mean_rh)
        mean_corrs.append(mean_corr if mean_corr is not None else 0.0)
        genre_rhs.append(genre_rh)

        delta_from_baseline = mean_rh - E_H_RAW_BASELINE
        print(f"  Mean R_H: {mean_rh:.4f}  "
              f"(delta from mask-geometry baseline: {delta_from_baseline:+.4f})")
        if mean_corr is not None:
            print(f"  Map similarity (Spearman rho): {mean_corr:.4f}")

        results[label_str] = {
            'mean_rh':          mean_rh,
            'map_corr':         mean_corr,
            'delta_baseline':   float(delta_from_baseline),
            'genre_rh':         genre_rh,
            'randomised_layers': list(randomised_so_far),
        }

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("Cascading Randomisation Summary")
    print("=" * 60)
    print(f"\n  Mask-geometry baseline E_H_raw : {E_H_RAW_BASELINE:.4f}")
    print(f"\n  {'Step':<25} {'Mean R_H':>10} "
          f"{'Delta':>10} {'Map rho':>10}")
    print("  " + "-" * 60)
    print(f"  {'Trained':<25} {mean_rhs[0]:>10.4f} "
          f"{'---':>10} {'1.0000':>10}")
    for i, lbl in enumerate(step_labels[1:], 1):
        delta = mean_rhs[i] - E_H_RAW_BASELINE
        rho   = mean_corrs[i]
        print(f"  {lbl:<25} {mean_rhs[i]:>10.4f} "
              f"{delta:>+10.4f} {rho:>10.4f}")

    # Interpretation
    final_rh    = mean_rhs[-1]
    final_delta = final_rh - E_H_RAW_BASELINE
    trained_delta = mean_rhs[0] - E_H_RAW_BASELINE
    collapse_pct = 1.0 - abs(final_delta) / (abs(trained_delta) + 1e-8)

    print(f"\n  Trained model delta from baseline : {trained_delta:+.4f}")
    print(f"  Fully randomised delta from baseline: {final_delta:+.4f}")
    print(f"  Collapse toward baseline: {collapse_pct*100:.1f}%")

    final_rh_val = mean_rhs[-1]
    if np.isnan(final_rh_val):
        conclusion = ("Gradient collapses to zero under full randomisation "
                      "(all-zero Grad-CAM map, degenerate R_H). "
                      "H-GradCAM output is weight-dependent. "
                      "Sanity check PASSED — maps are not input-structure artifacts.")
    elif abs(final_delta) < 0.02:
        conclusion = ("R_H collapses to the mask-geometry baseline under "
                      "full randomisation — H-GradCAM output is "
                      "weight-dependent. Sanity check PASSED.")
    else:
        conclusion = ("R_H does not fully collapse to baseline under "
                      "full randomisation — residual structure may reflect "
                      "fixed HPSS/coherence priors. Sanity check PARTIAL.")
    print(f"\n  Conclusion: {conclusion}")

    # ---- Figures ----
    fig1_path = os.path.join(RESULTS_DIR, 'fig_10_01_rh_decay.png')
    fig2_path = os.path.join(RESULTS_DIR, 'fig_10_02_map_similarity.png')
    plot_rh_decay(step_labels, mean_rhs, E_H_RAW_BASELINE, fig1_path)
    plot_map_similarity(step_labels, mean_corrs, fig2_path)

    # ---- Save JSON ----
    out = {
        'mask_geometry_baseline': E_H_RAW_BASELINE,
        'trained_mean_rh':        mean_rhs[0],
        'trained_genre_rh':       genre_rhs[0],
        'conclusion':             conclusion,
        'steps':                  results,
    }
    out_path = os.path.join(RESULTS_DIR,
                            'exp10_cascading_randomisation.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    # ---- Upload ----
    print("\n[INFO] Uploading to Google Drive...")
    upload_to_drive(out_path,   'exp10_cascading_randomisation.json')
    upload_to_drive(fig1_path,  'fig_10_01_rh_decay.png')
    upload_to_drive(fig2_path,  'fig_10_02_map_similarity.png')

    print("\n" + "=" * 60)
    print("Program 11 completed successfully!")
    print("=" * 60)
    print(f"\n  Trained R_H      : {mean_rhs[0]:.4f}")
    print(f"  Fully rand R_H   : {mean_rhs[-1]:.4f}")
    print(f"  Baseline E_H_raw : {E_H_RAW_BASELINE:.4f}")
    print(f"  Conclusion       : {conclusion}")


if __name__ == "__main__":
    main()