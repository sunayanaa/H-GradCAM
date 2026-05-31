"""
Program: 03_exp2_faithfulness.py
Version: 1.5
Description:
    Evaluates faithfulness of H-GradCAM vs Vanilla Grad-CAM and Grad-CAM++ on GTZAN.
    Implements Deletion AUC (DAUC) and Insertion AUC (IAUC) metrics per
    Petsiuk et al. (2018) using a mean-CQT baseline with temperature scaling.

Input:
    - model_01_baseline_ls.pth   (Label-smoothed CQT backbone from Experiment 1 v1.4)
    - gtzan_cqt_cache.pkl        (Cached CQT spectrograms — unchanged from Experiment 1)

Output:
    - exp2_faithfulness_results.json     (DAUC/IAUC per method + per genre)
    - fig_03_01_dauc_iauc_curves.png     (Deletion and insertion curves figure)
    - table_03_01_faithfulness.json      (Table 2 for paper)

GPU Required: Yes

Change Log:
    v1.5 - FIX: Rewrote compute_hgradcam to use Option A — input-space coherence
                 masking. v1.4 applied coherence weighting at feature-map resolution
                 (~9x5 spatial after four stride-2 layers), which destroys harmonic
                 structure. v1.5 computes a standard Grad-CAM base map, upsamples
                 it to full CQT resolution (130, 84), then multiplies by the
                 coherence map C and HPSS masks at full 84-bin frequency resolution
                 where harmonic partials are actually resolvable. This is the
                 mechanistic change that differentiates H-GradCAM from Grad-CAM
                 in a musically meaningful way.
    v1.4 - Temperature scaling T=3.0; stratified test split; ls model path.
    v1.3 - Mean CQT baseline.
    v1.2 - DAUC/IAUC normalisation fix; insertion protocol fix; coherence fix.
    v1.1 - Saliency/CQT dimension mismatch fix.
    v1.0 - Initial implementation.
"""

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scikit-learn matplotlib seaborn tqdm pandas -q

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import json
import pickle
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, median_filter
import warnings
import shutil
warnings.filterwarnings("ignore")

# --- Fix PyTorch 2.6 weights_only warning ---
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
    print("\n[ERROR] GPU not detected. Switch Colab runtime to T4 GPU and restart.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")

# --- Mount Google Drive ---
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# Google Drive Utilities
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"  # Persistent storage

def ensure_project_dir():
    """Create project directory in Google Drive if it doesn't exist."""
    os.makedirs(PROJECT_DIR, exist_ok=True)

def save_to_drive(local_path, remote_name):
    """Copy a local file to Google Drive project folder."""
    ensure_project_dir()
    dest_path = os.path.join(PROJECT_DIR, remote_name)
    try:
        shutil.copy2(local_path, dest_path)
        print(f"  [DRIVE OK] {local_path}  →  {dest_path}")
    except Exception as e:
        print(f"  [DRIVE FAIL] {local_path}: {e}")

def load_from_drive(remote_name, local_path):
    """Copy a file from Google Drive project folder to local path."""
    ensure_project_dir()
    src_path = os.path.join(PROJECT_DIR, remote_name)
    if os.path.exists(src_path):
        try:
            shutil.copy2(src_path, local_path)
            print(f"  [DRIVE OK] {src_path}  →  {local_path}")
            return True
        except Exception as e:
            print(f"  [DRIVE FAIL] copy from {src_path}: {e}")
            return False
    else:
        print(f"  [DRIVE MISSING] {src_path} not found")
        return False

def list_drive_files():
    """List files in the Google Drive project directory."""
    ensure_project_dir()
    try:
        return [f for f in os.listdir(PROJECT_DIR) if os.path.isfile(os.path.join(PROJECT_DIR, f))]
    except Exception as e:
        print(f"  [DRIVE] Could not list files: {e}")
        return []

def safe_torch_load(filepath):
    return torch.load(filepath, weights_only=False)

# ============================================================================
# Configuration
# ============================================================================
class Config:
    # Audio / CQT
    SAMPLE_RATE       = 22050
    HOP_LENGTH        = 512
    N_BINS            = 84
    BINS_PER_OCTAVE   = 12
    FMIN              = 32.7
    SEGMENT_DURATION  = 3.0
    N_CLASSES         = 10

    # HPSS
    HPSS_MEDIAN_FREQ  = 31
    HPSS_MEDIAN_TIME  = 31
    HPSS_BETA         = 2.0

    # Harmonic coherence
    N_HARMONICS       = 8
    SIGMA_HARMONIC    = 1.5
    AC_LAG_MIN        = 5
    AC_LAG_MAX        = 40

    # Perturbation
    N_PERTURBATION_STEPS = 50

    # v1.4: Temperature scaling — T=3.0 diagnosed from logit sweep.
    # Reduces mean-baseline confidence from 0.63 → 0.24 on label-smoothed model.
    TEMPERATURE       = 3.0

    # Drive paths — v1.4: points to label-smoothed model
    DRIVE_MODEL_PATH    = "model_01_baseline_ls.pth"
    DRIVE_CQT_CACHE     = "gtzan_cqt_cache.pkl"
    DRIVE_RESULTS       = "exp2_faithfulness_results.json"
    DRIVE_DAUC_CURVE    = "fig_03_01_dauc_iauc_curves.png"
    DRIVE_TABLE         = "table_03_01_faithfulness.json"
    RESULTS_DIR         = "/content/results_faithfulness"

cfg = Config()
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# ============================================================================
# Model Definition  (identical to Experiment 1)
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
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ShortChunkResNet(nn.Module):
    def __init__(self, n_classes=10, in_channels=1):
        super().__init__()
        self.conv1           = nn.Conv2d(in_channels, 64, 3, 1, 1)
        self.bn1             = nn.BatchNorm2d(64)
        self.layer1          = self._make_layer(64,  64,  2, stride=1)
        self.layer2          = self._make_layer(64,  128, 2, stride=2)
        self.layer3          = self._make_layer(128, 256, 2, stride=2)
        self.layer4          = self._make_layer(256, 512, 2, stride=2)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc              = nn.Linear(512, n_classes)
        self.gradients       = None
        self.activations     = None
        self._register_hooks()

    def _make_layer(self, in_ch, out_ch, n_blocks, stride):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, n_blocks):
            layers.append(ResidualBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def _register_hooks(self):
        self.layer4.register_forward_hook(
            lambda m, inp, out: setattr(self, 'activations', out)
        )
        self.layer4.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0])
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_avg_pool(x)
        return self.fc(x.view(x.size(0), -1))

# ============================================================================
# Stratified Test Split  [v1.4 — ADDITION 2]
# ============================================================================
def build_stratified_test_split(all_data, n_folds=10):
    """
    Return a stratified 10% test split that guarantees all 10 genres
    are represented.

    The CQT cache is stored genre-sequentially (all blues first, then
    classical, etc.). A naive all_data[:fold_size] slice returns only
    blues segments. This function takes the first 1/n_folds samples
    from each genre bucket instead.
    """
    genre_buckets = defaultdict(list)
    for idx, (_, label) in enumerate(all_data):
        genre_buckets[label].append(idx)

    test_indices = []
    for label in range(len(GENRES)):
        indices = genre_buckets[label]
        n_test  = max(1, len(indices) // n_folds)
        test_indices.extend(indices[:n_test])

    test_data = [all_data[i] for i in sorted(test_indices)]

    # Report distribution
    counts = defaultdict(int)
    for _, label in test_data:
        counts[GENRES[label]] += 1
    print(f"[INFO] Stratified test set: {len(test_data)} samples")
    print(f"[INFO] Per-genre counts: "
          + "  ".join(f"{g}={counts[g]}" for g in GENRES))
    return test_data

# ============================================================================
# HPSS
# ============================================================================
def hpss_separation(cqt_magnitude, median_freq=31, median_time=31, beta=2.0):
    """
    Harmonic-Percussive Source Separation via median filtering.
    Input shape: (time, freq). Returns H, P, M_H, M_P.
    """
    H   = median_filter(cqt_magnitude, size=(1, median_freq), mode='reflect')
    P   = median_filter(cqt_magnitude, size=(median_time, 1), mode='reflect')
    M_H = H**beta / (H**beta + P**beta + 1e-8)
    M_P = 1.0 - M_H
    return H, P, M_H, M_P

# ============================================================================
# Harmonic Coherence Map
# ============================================================================
def compute_harmonic_coherence(cqt_magnitude,
                                n_harmonics=8,
                                sigma=1.5,
                                lag_min=5,
                                lag_max=40):
    """
    C(t, k) in [0, 1]: participation of each CQT bin in a locally
    detected harmonic series.

    For each time frame, autocorrelation of the log-magnitude spectrum
    estimates the dominant harmonic bin-spacing (F0 proxy). Bins that
    align with harmonics of the detected partial series receive high
    coherence scores.

    Input : cqt_magnitude (time, freq)
    Output: C             (time, freq), values in [0, 1]
    """
    time_frames, n_bins = cqt_magnitude.shape
    C       = np.zeros((time_frames, n_bins), dtype=np.float32)
    log_mag = np.log1p(cqt_magnitude)

    for t in range(time_frames):
        frame     = log_mag[t]
        frame_max = frame.max() + 1e-8

        # F0-proxy: dominant lag via autocorrelation of log-magnitude
        ac       = np.correlate(frame, frame, mode='full')
        ac       = ac[len(ac) // 2:]
        peak_lag = int(np.argmax(ac[lag_min:lag_max])) + lag_min

        for k in range(n_bins):
            score = 0.0
            for n in range(1, n_harmonics + 1):
                partial_bin = k + n * peak_lag
                if partial_bin >= n_bins:
                    break
                score += frame[partial_bin] / frame_max
            C[t, k] = np.tanh(score)

    return C

# ============================================================================
# Saliency Utilities
# ============================================================================
def _normalise(cam):
    """Min-max normalise to [0, 1]; return zeros if map is flat."""
    lo, hi = cam.min(), cam.max()
    if hi > lo:
        return (cam - lo) / (hi - lo + 1e-8)
    return np.zeros_like(cam)

def _resize_to(saliency, target_shape):
    """Bilinear resize of a 2-D saliency map to target_shape."""
    if saliency.shape == target_shape:
        return saliency
    ry = target_shape[0] / saliency.shape[0]
    rx = target_shape[1] / saliency.shape[1]
    return zoom(saliency, (ry, rx), order=1)

# ============================================================================
# Saliency Methods
# ============================================================================
def compute_gradcam(model, input_tensor, target_class, device):
    """Standard Grad-CAM (Selvaraju et al. 2017)."""
    model.zero_grad()
    inp    = input_tensor.to(device).detach().requires_grad_(True)
    output = model(inp)
    output[0, target_class].backward()

    grads   = model.gradients[0]           # (C, H, W)
    acts    = model.activations[0]         # (C, H, W)
    weights = grads.mean(dim=(1, 2))       # (C,)
    cam     = (weights[:, None, None] * acts).sum(dim=0)
    return _normalise(F.relu(cam).cpu().detach().numpy())


def compute_gradcam_plusplus(model, input_tensor, target_class, device):
    """Grad-CAM++ (Chattopadhyay et al. 2018)."""
    model.zero_grad()
    inp    = input_tensor.to(device).detach().requires_grad_(True)
    output = model(inp)
    output[0, target_class].backward()

    grads  = model.gradients[0]
    acts   = model.activations[0]
    grads2 = grads ** 2
    grads3 = grads ** 3
    denom  = 2.0 * grads2 + (acts * grads3).sum(dim=(1, 2), keepdim=True) + 1e-8
    alpha  = grads2 / denom
    weights = (alpha * F.relu(grads)).sum(dim=(1, 2))
    cam    = (weights[:, None, None] * acts).sum(dim=0)
    return _normalise(F.relu(cam).cpu().detach().numpy())


def compute_hgradcam(model, input_tensor, target_class, device,
                     cqt_magnitude, M_H, M_P, lambda_mix=0.5):
    """
    H-GradCAM (Option A — input-space coherence masking).

    Computes a standard Grad-CAM base map at feature-map resolution,
    upsamples it to full CQT input resolution (130, 84), then splits
    it into harmonic and percussive streams by multiplying with the
    harmonic coherence map C and HPSS masks at full frequency resolution.

    Rationale: feature-map resolution after four stride-2 layers is
    approximately 9x5 — too coarse to resolve individual harmonic
    partials in the 84-bin CQT frequency axis. Applying C and M_H/M_P
    at input resolution preserves the full harmonic structure.

    Returns (cam_h, cam_p, cam_joint), all shape (time, freq).
    cam_joint = lambda_mix * cam_h + (1 - lambda_mix) * cam_p
    """
    # Step 1 — Harmonic coherence map at full CQT input resolution
    C = compute_harmonic_coherence(
        cqt_magnitude,
        n_harmonics=cfg.N_HARMONICS,
        sigma=cfg.SIGMA_HARMONIC,
        lag_min=cfg.AC_LAG_MIN,
        lag_max=cfg.AC_LAG_MAX
    )   # shape: (time, freq) == cqt_magnitude.shape

    # Step 2 — Standard Grad-CAM base map at feature-map resolution
    model.zero_grad()
    inp    = input_tensor.to(device).detach().requires_grad_(True)
    output = model(inp)
    output[0, target_class].backward()

    grads   = model.gradients[0]    # (C_feat, H_feat, W_feat)
    acts    = model.activations[0]  # (C_feat, H_feat, W_feat)
    weights = grads.mean(dim=(1, 2))  # standard uniform pooling: (C_feat,)

    cam_base = F.relu(
        (weights[:, None, None] * acts).sum(dim=0)
    ).cpu().detach().numpy()   # (H_feat, W_feat)

    # Step 3 — Upsample base CAM to full CQT input resolution
    cam_full = _normalise(_resize_to(cam_base, cqt_magnitude.shape))
    # cam_full is now (130, 84) — same shape as C, M_H, M_P

    # Step 4 — Split into harmonic and percussive streams at input resolution.
    # C and M_H/M_P are both at (130, 84); harmonic structure is fully resolved.
    cam_h = _normalise(cam_full * C * M_H)           # high where harmonic + salient
    cam_p = _normalise(cam_full * (1.0 - C) * M_P)  # high where percussive + salient

    # Step 5 — Joint map
    cam_joint = _normalise(lambda_mix * cam_h + (1.0 - lambda_mix) * cam_p)
    return cam_h, cam_p, cam_joint

# ============================================================================
# Confidence with Temperature Scaling  [v1.4 — ADDITION 1]
# ============================================================================
def compute_confidence(model, cqt_np, device, temperature=None):
    """
    Return (confidence, predicted_class) for a 2-D CQT array.

    temperature: divides logits before softmax to produce calibrated
    probabilities. T=3.0 diagnosed from logit sweep on label-smoothed
    model — reduces mean-baseline confidence from 0.63 to 0.24.
    Predictions (argmax) are identical regardless of temperature.
    """
    if temperature is None:
        temperature = cfg.TEMPERATURE
    x = torch.FloatTensor(cqt_np[None, None, :, :]).to(device)
    with torch.no_grad():
        logits = model(x) / temperature
        probs  = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return conf.item(), pred.item()

# ============================================================================
# Perturbation Utilities
# ============================================================================
def _sorted_freq_indices(saliency_2d):
    """Frequency bins sorted by mean saliency across time, descending."""
    return np.argsort(saliency_2d.mean(axis=0))[::-1].copy()


def _apply_perturbation(cqt_full, sorted_freq_idx, step, n_steps, mode, baseline):
    """
    Build one perturbation step.

    Deletion : start from cqt_full, replace top-ranked bins with
               baseline (mean CQT) values — keeps BatchNorm
               activations in-distribution.
    Insertion: start from baseline, reveal top-ranked bins from
               cqt_full progressively.
    """
    n_bins_total  = len(sorted_freq_idx)
    n_bins_to_act = min(max(1, int((step + 1) / n_steps * n_bins_total)),
                        n_bins_total)

    if mode == 'deletion':
        perturbed = cqt_full.copy()
        for i in range(n_bins_to_act):
            b = sorted_freq_idx[i]
            perturbed[:, b] = baseline[:, b]
    else:
        perturbed = baseline.copy()
        for i in range(n_bins_to_act):
            b = sorted_freq_idx[i]
            perturbed[:, b] = cqt_full[:, b]

    return perturbed


def compute_dauc_iauc(model, cqt, saliency, target_class,
                      device, n_steps, baseline):
    """
    DAUC and IAUC for one sample.

    Protocol: Petsiuk et al. (2018), adapted for audio CQT input.
    Baseline: mean CQT across test set (not zero — avoids BatchNorm pathology).
    Metric  : raw trapezoid area, no normalisation by original confidence.
    Lower DAUC = better. Higher IAUC = better.
    """
    if saliency.shape != cqt.shape:
        saliency = _resize_to(saliency, cqt.shape)

    sorted_idx = _sorted_freq_indices(saliency)
    x_axis     = np.linspace(0.0, 1.0, n_steps + 1)

    # Deletion: confidence should fall as most-salient bins are removed
    orig_conf, _ = compute_confidence(model, cqt, device)
    del_confs    = [orig_conf]
    for step in range(n_steps):
        p    = _apply_perturbation(cqt, sorted_idx, step, n_steps,
                                   mode='deletion', baseline=baseline)
        c, _ = compute_confidence(model, p, device)
        del_confs.append(c)

    # Insertion: confidence should rise as most-salient bins are revealed
    base_conf, _ = compute_confidence(model, baseline, device)
    ins_confs    = [base_conf]
    for step in range(n_steps):
        p    = _apply_perturbation(cqt, sorted_idx, step, n_steps,
                                   mode='insertion', baseline=baseline)
        c, _ = compute_confidence(model, p, device)
        ins_confs.append(c)

    dauc = float(np.trapz(del_confs, x_axis))
    iauc = float(np.trapz(ins_confs, x_axis))
    return dauc, iauc, del_confs, ins_confs

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Experiment 2: Faithfulness Evaluation (DAUC / IAUC)")
    print("H-GradCAM vs Vanilla Grad-CAM vs Grad-CAM++")
    print("=" * 60)
    print(f"Model         : {cfg.DRIVE_MODEL_PATH}")
    print(f"Temperature   : {cfg.TEMPERATURE}")
    print(f"Perturbations : {cfg.N_PERTURBATION_STEPS} steps")

    device = torch.device('cuda')
    print(f"Device        : {device}")

    # ---- Load model from Drive ----
    print("\n[INFO] Loading trained CQT backbone from Google Drive...")
    local_model = "/content/cqt_backbone.pth"
    drive_files = list_drive_files()
    
    if cfg.DRIVE_MODEL_PATH in drive_files:
        if not load_from_drive(cfg.DRIVE_MODEL_PATH, local_model):
            print("[ERROR] Could not download model from Drive.")
            sys.exit(1)
    else:
        print(f"[ERROR] {cfg.DRIVE_MODEL_PATH} not found in Drive.")
        sys.exit(1)

    model = ShortChunkResNet(n_classes=cfg.N_CLASSES).to(device)
    ckpt  = safe_torch_load(local_model)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    print("[INFO] Model loaded successfully.")

    # ---- Load CQT cache from Drive ----
    print("\n[INFO] Loading CQT cache from Google Drive...")
    local_cache = "/content/cqt_data.pkl"
    if cfg.DRIVE_CQT_CACHE in drive_files:
        if not load_from_drive(cfg.DRIVE_CQT_CACHE, local_cache):
            print("[ERROR] Could not download CQT cache from Drive.")
            sys.exit(1)
    else:
        print(f"[ERROR] {cfg.DRIVE_CQT_CACHE} not found in Drive.")
        sys.exit(1)

    with open(local_cache, 'rb') as f:
        all_data = pickle.load(f)
    print(f"[INFO] Total segments in cache: {len(all_data)}")

    # ---- Stratified test split [v1.4 ADDITION 2] ----
    print("\n[INFO] Building stratified test split...")
    test_data = build_stratified_test_split(all_data, n_folds=10)

    # ---- Mean CQT baseline ----
    print("\n[INFO] Computing mean CQT baseline across test set...")
    all_cqts = np.stack([cqt for cqt, _ in test_data], axis=0)  # (N, T, F)
    mean_cqt = all_cqts.mean(axis=0)                             # (T, F)
    print(f"  Shape : {mean_cqt.shape}")
    print(f"  Values: mean={mean_cqt.mean():.4f}  "
          f"min={mean_cqt.min():.4f}  max={mean_cqt.max():.4f}")

    # Sanity checks with temperature scaling
    mean_conf, mean_pred = compute_confidence(model, mean_cqt, device)
    zero_conf, zero_pred = compute_confidence(
        model, np.zeros_like(mean_cqt), device)
    print(f"\n[INFO] Baseline confidences at T={cfg.TEMPERATURE}:")
    print(f"  Mean-baseline : conf={mean_conf:.4f}  pred={GENRES[mean_pred]}")
    print(f"  Zero-baseline : conf={zero_conf:.4f}  pred={GENRES[zero_pred]}")

    if mean_conf > 0.4:
        print(f"\n[WARNING] Mean-baseline confidence {mean_conf:.4f} > 0.4 "
              f"even at T={cfg.TEMPERATURE}. Consider increasing TEMPERATURE "
              f"in Config. Proceeding — results are still comparable across "
              f"methods.")
    else:
        print(f"\n[OK] Mean-baseline confidence {mean_conf:.4f} is within "
              f"acceptable range. Protocol is valid.")

    # ---- Accumulate results ----
    methods = ['gradcam', 'gradcam_plusplus', 'hgradcam']
    results = {m: {'dauc': [], 'iauc': [],
                   'dauc_by_genre': defaultdict(list),
                   'iauc_by_genre': defaultdict(list)} for m in methods}
    curve_sums = {m: {'del': None, 'ins': None} for m in methods}
    n_valid    = 0
    n_skipped  = 0

    METHOD_LABELS = {
        'gradcam':          'Grad-CAM',
        'gradcam_plusplus': 'Grad-CAM++',
        'hgradcam':         'H-GradCAM (Ours)',
    }

    for cqt, label in tqdm(test_data, desc="Processing samples"):

        orig_conf, pred = compute_confidence(model, cqt, device)
        if pred != label:
            n_skipped += 1
            continue

        n_valid   += 1
        cqt_tensor = torch.FloatTensor(cqt[None, None, :, :]).to(device)

        _, _, M_H, M_P = hpss_separation(
            cqt, cfg.HPSS_MEDIAN_FREQ, cfg.HPSS_MEDIAN_TIME, cfg.HPSS_BETA
        )

        # Compute all three saliency maps
        sal = {
            'gradcam':          compute_gradcam(
                                    model, cqt_tensor, label, device),
            'gradcam_plusplus': compute_gradcam_plusplus(
                                    model, cqt_tensor, label, device),
            'hgradcam':         compute_hgradcam(
                                    model, cqt_tensor, label, device,
                                    cqt, M_H, M_P)[2],   # joint map
        }

        # DAUC / IAUC
        for m in methods:
            dauc, iauc, del_c, ins_c = compute_dauc_iauc(
                model, cqt, sal[m], label, device,
                cfg.N_PERTURBATION_STEPS,
                baseline=mean_cqt
            )
            results[m]['dauc'].append(dauc)
            results[m]['iauc'].append(iauc)
            results[m]['dauc_by_genre'][GENRES[label]].append(dauc)
            results[m]['iauc_by_genre'][GENRES[label]].append(iauc)

            del_arr = np.array(del_c)
            ins_arr = np.array(ins_c)
            if curve_sums[m]['del'] is None:
                curve_sums[m]['del'] = del_arr.copy()
                curve_sums[m]['ins'] = ins_arr.copy()
            else:
                curve_sums[m]['del'] += del_arr
                curve_sums[m]['ins'] += ins_arr

    print(f"\n[INFO] Valid samples used   : {n_valid}")
    print(f"[INFO] Skipped (misclassified): {n_skipped}")

    # ---- Aggregate results ----
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)

    final = {}
    for m in methods:
        da = np.array(results[m]['dauc'])
        ia = np.array(results[m]['iauc'])
        final[m] = {
            'dauc_mean':     float(da.mean()),
            'dauc_std':      float(da.std()),
            'iauc_mean':     float(ia.mean()),
            'iauc_std':      float(ia.std()),
            'n_samples':     int(n_valid),
            'dauc_by_genre': {g: float(np.mean(v))
                              for g, v in results[m]['dauc_by_genre'].items()},
            'iauc_by_genre': {g: float(np.mean(v))
                              for g, v in results[m]['iauc_by_genre'].items()},
        }
        print(f"\n{METHOD_LABELS[m]}:")
        print(f"  DAUC: {final[m]['dauc_mean']:.4f} ± {final[m]['dauc_std']:.4f}"
              f"  (↓ better)")
        print(f"  IAUC: {final[m]['iauc_mean']:.4f} ± {final[m]['iauc_std']:.4f}"
              f"  (↑ better)")

    # ---- Paper table ----
    print("\n" + "=" * 60)
    print("Table 2: Faithfulness Metrics (Mean ± Std)")
    print("=" * 60)
    print(f"{'Method':<22} {'DAUC ↓':<24} {'IAUC ↑':<24}")
    print("-" * 70)
    for m in methods:
        d = f"{final[m]['dauc_mean']:.4f} ± {final[m]['dauc_std']:.4f}"
        i = f"{final[m]['iauc_mean']:.4f} ± {final[m]['iauc_std']:.4f}"
        print(f"{METHOD_LABELS[m]:<22} {d:<24} {i:<24}")

    # ---- Per-genre DAUC breakdown ----
    print("\n" + "=" * 60)
    print("Per-Genre DAUC: H-GradCAM vs Grad-CAM")
    print("=" * 60)
    print(f"{'Genre':<12} {'Grad-CAM':>10} {'H-GradCAM':>12} {'Delta':>8}  Note")
    print("-" * 55)
    for g in GENRES:
        gc_d  = final['gradcam']['dauc_by_genre'].get(g, float('nan'))
        hgc_d = final['hgradcam']['dauc_by_genre'].get(g, float('nan'))
        delta = hgc_d - gc_d
        marker = "✓ H-GradCAM better" if delta < 0 else ""
        print(f"{g:<12} {gc_d:>10.4f} {hgc_d:>12.4f} {delta:>+8.4f}  {marker}")

    # ---- Per-genre IAUC breakdown ----
    print("\n" + "=" * 60)
    print("Per-Genre IAUC: H-GradCAM vs Grad-CAM")
    print("=" * 60)
    print(f"{'Genre':<12} {'Grad-CAM':>10} {'H-GradCAM':>12} {'Delta':>8}  Note")
    print("-" * 55)
    for g in GENRES:
        gc_i  = final['gradcam']['iauc_by_genre'].get(g, float('nan'))
        hgc_i = final['hgradcam']['iauc_by_genre'].get(g, float('nan'))
        delta = hgc_i - gc_i
        marker = "✓ H-GradCAM better" if delta > 0 else ""
        print(f"{g:<12} {gc_i:>10.4f} {hgc_i:>12.4f} {delta:>+8.4f}  {marker}")

    # ---- Deletion / Insertion curves figure ----
    x       = np.linspace(0.0, 1.0, cfg.N_PERTURBATION_STEPS + 1)
    colours = {'gradcam': '#2166ac', 'gradcam_plusplus': '#4dac26',
               'hgradcam': '#d6604d'}
    styles  = {'gradcam': '-',       'gradcam_plusplus': '--',
               'hgradcam': '-'}
    lws     = {'gradcam': 1.5,       'gradcam_plusplus': 1.5,
               'hgradcam': 2.2}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for m in methods:
        avg_del = curve_sums[m]['del'] / n_valid
        avg_ins = curve_sums[m]['ins'] / n_valid
        axes[0].plot(x, avg_del, label=METHOD_LABELS[m],
                     color=colours[m], linestyle=styles[m], linewidth=lws[m])
        axes[1].plot(x, avg_ins, label=METHOD_LABELS[m],
                     color=colours[m], linestyle=styles[m], linewidth=lws[m])

    for ax, title, xlabel in [
        (axes[0],
         f'Deletion curves  (lower AUC = better, T={cfg.TEMPERATURE})',
         'Fraction of frequency bands deleted'),
        (axes[1],
         f'Insertion curves  (higher AUC = better, T={cfg.TEMPERATURE})',
         'Fraction of frequency bands revealed'),
    ]:
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel('Model confidence', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    plt.tight_layout()
    fig_path = '/content/fig_03_01_dauc_iauc_curves.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Figure saved: {fig_path}")

    # ---- Save JSON outputs ----
    results_path = os.path.join(cfg.RESULTS_DIR, 'exp2_faithfulness_results.json')
    table_path   = os.path.join(cfg.RESULTS_DIR, 'table_03_01_faithfulness.json')

    baseline_meta = {
        'type':               'mean_cqt',
        'shape':              list(mean_cqt.shape),
        'mean_value':         float(mean_cqt.mean()),
        'temperature':        cfg.TEMPERATURE,
        'conf_at_mean_baseline': float(mean_conf),
        'pred_at_mean_baseline': GENRES[mean_pred],
        'conf_at_zero_baseline': float(zero_conf),
    }

    with open(results_path, 'w') as f:
        json.dump({'baseline': baseline_meta, 'results': final}, f, indent=2)

    table_out = {m: {k: v for k, v in final[m].items()
                     if 'by_genre' not in k} for m in methods}
    with open(table_path, 'w') as f:
        json.dump(table_out, f, indent=2)

    # ---- Upload to Google Drive ----
    print("\n[INFO] Saving results to Google Drive...")
    save_to_drive(fig_path,      cfg.DRIVE_DAUC_CURVE)
    save_to_drive(results_path,  cfg.DRIVE_RESULTS)
    save_to_drive(table_path,    cfg.DRIVE_TABLE)

    # --- Sync to ensure all writes are flushed ---
    print("\n[SYNC] Flushing file system buffers...")
    os.sync()
    print("[SYNC] Complete.")

    print("\n" + "=" * 60)
    print("Experiment 2 completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()