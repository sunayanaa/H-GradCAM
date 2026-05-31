"""
Program: 04_exp3_harmonic_dominance.py
Version: 1.0
Description:
    Experiment 3 — Harmonic/Percussive Saliency Dominance Analysis.

    For each correctly classified test sample, computes the harmonic
    saliency ratio R_H = ||L_H||_1 / (||L_H||_1 + ||L_P||_1) using
    H-GradCAM (Option A, input-space coherence masking from v1.5).

    R_H in [0,1]. High R_H: harmonic saliency dominates the genre
    decision. Low R_H: percussive saliency dominates.

    Aggregates R_H per genre, runs Mann-Whitney U test comparing
    harmonically-dominant vs percussively-dominant genre groups,
    and produces a box plot figure.

    The per-genre stream assignment table produced here (dominant
    stream H or P per genre) is consumed by Experiment 2  to
    evaluate faithfulness using the genre-appropriate saliency stream.

Input:
    - model_01_baseline_ls.pth    (Label-smoothed CQT backbone)
    - gtzan_cqt_cache.pkl         (Cached CQT spectrograms)

Output (Drive + local):
    - exp3_rh_results.json         R_H mean/std per genre + stats
    - fig_03_02_rh_boxplot.png     Box plot: R_H per genre
    - table_03_02_rh_genre.json    Stream assignment table for Exp2 v1.6

GPU Required: Yes

Change Log:
    v1.0 - Initial implementation.
"""

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scikit-learn matplotlib seaborn tqdm scipy -q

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
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.ndimage import zoom, median_filter
from scipy.stats import mannwhitneyu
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
    # Audio / CQT — identical to Experiment 1 and 2
    SAMPLE_RATE      = 22050
    HOP_LENGTH       = 512
    N_BINS           = 84
    BINS_PER_OCTAVE  = 12
    FMIN             = 32.7
    SEGMENT_DURATION = 3.0
    N_CLASSES        = 10

    # HPSS
    HPSS_MEDIAN_FREQ = 31
    HPSS_MEDIAN_TIME = 31
    HPSS_BETA        = 2.0

    # Harmonic coherence
    N_HARMONICS      = 8
    SIGMA_HARMONIC   = 1.5
    AC_LAG_MIN       = 12
    AC_LAG_MAX       = 36

    # Temperature scaling — same as Experiment 2
    TEMPERATURE      = 3.0

    # R_H threshold for stream assignment
    RH_THRESHOLD     = 0.5

    # Drive paths
    DRIVE_MODEL_PATH   = "model_01_baseline_ls.pth"
    DRIVE_CQT_CACHE    = "gtzan_cqt_cache.pkl"
    DRIVE_RH_RESULTS   = "exp3_rh_results.json"
    DRIVE_RH_BOXPLOT   = "fig_03_02_rh_boxplot.png"
    DRIVE_RH_TABLE     = "table_03_02_rh_genre.json"

    RESULTS_DIR      = "/content/results_exp3"

cfg = Config()
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Genre groups — musicologically motivated prior.
# These are the *hypothesised* groups before seeing the data.
# Experiment 3 validates or refutes this prior via R_H.
HARMONIC_PRIOR    = {'classical', 'jazz', 'blues', 'country'}
PERCUSSIVE_PRIOR  = {'metal', 'hiphop', 'rock', 'disco'}
MIXED_PRIOR       = {'reggae', 'pop'}

# ============================================================================
# Model Definition  (identical to Experiments 1 and 2)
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
# Stratified Test Split  (identical to Experiment 2)
# ============================================================================
def build_stratified_test_split(all_data, n_folds=10):
    genre_buckets = defaultdict(list)
    for idx, (_, label) in enumerate(all_data):
        genre_buckets[label].append(idx)

    test_indices = []
    for label in range(len(GENRES)):
        indices = genre_buckets[label]
        n_test  = max(1, len(indices) // n_folds)
        test_indices.extend(indices[:n_test])

    test_data = [all_data[i] for i in sorted(test_indices)]
    counts    = defaultdict(int)
    for _, label in test_data:
        counts[GENRES[label]] += 1
    print(f"[INFO] Stratified test set : {len(test_data)} samples")
    print(f"[INFO] Per-genre counts    : "
          + "  ".join(f"{g}={counts[g]}" for g in GENRES))
    return test_data

# ============================================================================
# HPSS  (identical to Experiment 2)
# ============================================================================
def hpss_separation(cqt_magnitude, median_freq=31, median_time=31, beta=2.0):
    H   = median_filter(cqt_magnitude, size=(1, median_freq), mode='reflect')
    P   = median_filter(cqt_magnitude, size=(median_time, 1), mode='reflect')
    M_H = H**beta / (H**beta + P**beta + 1e-8)
    M_P = 1.0 - M_H
    return H, P, M_H, M_P

# ============================================================================
# Harmonic Coherence Map  (identical to Experiment 2)
# ============================================================================
def compute_harmonic_coherence(cqt_magnitude,
                                n_harmonics=8,
                                sigma=1.5,
                                lag_min=5,
                                lag_max=40):
    time_frames, n_bins = cqt_magnitude.shape
    C       = np.zeros((time_frames, n_bins), dtype=np.float32)
    log_mag = np.log1p(cqt_magnitude)

    for t in range(time_frames):
        frame     = log_mag[t]
        frame_max = frame.max() + 1e-8
        ac        = np.correlate(frame, frame, mode='full')
        ac        = ac[len(ac) // 2:]
        peak_lag  = int(np.argmax(ac[lag_min:lag_max])) + lag_min
        if t == 0:
            print(f"  [DIAG t=0] peak_lag={peak_lag} bins (expected ~12 for harmonic, <12 for percussive)")
            
        for k in range(n_bins):
            score = 0.0
            for n in range(1, n_harmonics + 1):
                partial_bin = k + n * peak_lag
                if partial_bin >= n_bins:
                    break
                score += frame[partial_bin] / frame_max
            C[t, k] = np.tanh(score)

    return C   # (time, freq), values in [0, 1]

# ============================================================================
# Saliency Utilities  (identical to Experiment 2)
# ============================================================================
def _normalise(cam):
    lo, hi = cam.min(), cam.max()
    if hi > lo:
        return (cam - lo) / (hi - lo + 1e-8)
    return np.zeros_like(cam)

def _resize_to(saliency, target_shape):
    if saliency.shape == target_shape:
        return saliency
    ry = target_shape[0] / saliency.shape[0]
    rx = target_shape[1] / saliency.shape[1]
    return zoom(saliency, (ry, rx), order=1)

# ============================================================================
# H-GradCAM — Option A, input-space coherence masking  (identical to v1.5)
# ============================================================================
def compute_hgradcam(model, input_tensor, target_class, device,
                     cqt_magnitude, M_H, M_P, lambda_mix=0.5):
    """
    Returns (cam_h, cam_p, cam_joint).
    cam_h and cam_p are the primary outputs used in Experiment 3.
    """
    C = compute_harmonic_coherence(
        cqt_magnitude,
        n_harmonics=cfg.N_HARMONICS,
        sigma=cfg.SIGMA_HARMONIC,
        lag_min=cfg.AC_LAG_MIN,
        lag_max=cfg.AC_LAG_MAX
    )   # (time, freq)

    model.zero_grad()
    inp    = input_tensor.to(device).detach().requires_grad_(True)
    output = model(inp)
    output[0, target_class].backward()

    grads   = model.gradients[0]
    acts    = model.activations[0]
    weights = grads.mean(dim=(1, 2))

    cam_base = F.relu(
        (weights[:, None, None] * acts).sum(dim=0)
    ).cpu().detach().numpy()

    cam_full  = _normalise(_resize_to(cam_base, cqt_magnitude.shape))
    # Stream separation via HPSS masks at input resolution.
    # C retained for joint map weighting and visualisation;
    # R_H computed from HPSS-only streams for interpretable L1 comparison.
    cam_h     = _normalise(cam_full * M_H)
    cam_p     = _normalise(cam_full * M_P)
    cam_joint = _normalise(lambda_mix * cam_h * C + (1.0 - lambda_mix) * cam_p * (1.0 - C))
    return cam_h, cam_p, cam_joint

# ============================================================================
# Confidence with Temperature Scaling  (identical to Experiment 2)
# ============================================================================
def compute_confidence(model, cqt_np, device, temperature=None):
    if temperature is None:
        temperature = cfg.TEMPERATURE
    x = torch.FloatTensor(cqt_np[None, None, :, :]).to(device)
    with torch.no_grad():
        logits = model(x) / temperature
        probs  = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return conf.item(), pred.item()

# ============================================================================
# R_H Computation
# ============================================================================
def compute_rh(cam_h, cam_p):
    """
    R_H = ||cam_h||_1 / (||cam_h||_1 + ||cam_p||_1)

    Returns value in [0, 1].
    R_H > 0.5: harmonic saliency dominates.
    R_H < 0.5: percussive saliency dominates.
    Returns 0.5 if both maps are zero (degenerate case).
    """
    l1_h = float(cam_h.sum())
    l1_p = float(cam_p.sum())
    denom = l1_h + l1_p
    if denom < 1e-8:
        return 0.5   # degenerate — treat as neutral
    return l1_h / denom

# ============================================================================
# Box Plot Figure
# ============================================================================
def plot_rh_boxplot(rh_by_genre, stream_assignment, fig_path):
    """
    Box plot of R_H distributions per genre, sorted by mean R_H descending.
    Harmonic-assigned genres coloured blue; percussive-assigned red; mixed grey.
    Horizontal dashed line at R_H = 0.5.
    """
    # Sort genres by mean R_H descending
    genre_means = {g: np.mean(rh_by_genre[g]) for g in GENRES
                   if len(rh_by_genre[g]) > 0}
    sorted_genres = sorted(genre_means.keys(),
                           key=lambda g: genre_means[g], reverse=True)

    data   = [rh_by_genre[g] for g in sorted_genres]
    labels = [g.capitalize() for g in sorted_genres]

    colour_map = {'H': '#2166ac', 'P': '#d6604d', 'M': '#636363'}
    colours = [colour_map[stream_assignment[g]['stream']]
               for g in sorted_genres]

    fig, ax = plt.subplots(figsize=(12, 5))

    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2),
                    flierprops=dict(marker='o', markersize=3,
                                   alpha=0.4, linestyle='none'))

    for patch, colour in zip(bp['boxes'], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.75)

    # Threshold line
    ax.axhline(y=0.5, color='black', linestyle='--',
               linewidth=1.2, alpha=0.7, label='$R_H = 0.5$ threshold')

    ax.set_xticks(range(1, len(sorted_genres) + 1))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Harmonic Saliency Ratio $R_H$', fontsize=12)
    ax.set_title('H-GradCAM: Harmonic Saliency Ratio per Genre\n'
                 '(GTZAN, 10-fold stratified test set)',
                 fontsize=12)
    ax.set_ylim([0.0, 1.0])
    ax.grid(axis='y', alpha=0.3)

    # Legend
    legend_handles = [
        mpatches.Patch(facecolor='#2166ac', alpha=0.75, label='Harmonic-dominant (H)'),
        mpatches.Patch(facecolor='#d6604d', alpha=0.75, label='Percussive-dominant (P)'),
        mpatches.Patch(facecolor='#636363', alpha=0.75, label='Mixed (M)'),
        plt.Line2D([0], [0], color='black', linestyle='--',
                   linewidth=1.2, label='$R_H = 0.5$ threshold'),
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc='upper right')

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Box plot saved: {fig_path}")

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Experiment 3: Harmonic/Percussive Saliency Dominance")
    print("=" * 60)
    print(f"Model       : {cfg.DRIVE_MODEL_PATH}")
    print(f"Temperature : {cfg.TEMPERATURE}")
    print(f"R_H threshold: {cfg.RH_THRESHOLD}")

    device = torch.device('cuda')
    print(f"Device      : {device}")

    # Get list of files on Drive
    drive_files = list_drive_files()

    # ---- Load model from Drive ----
    print("\n[INFO] Loading label-smoothed CQT backbone from Google Drive...")
    local_model = "/content/cqt_backbone_ls.pth"
    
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
    local_cache = "/content/cqt_cache_exp3.pkl"
    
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

    # ---- Stratified test split ----
    print("\n[INFO] Building stratified test split...")
    test_data = build_stratified_test_split(all_data, n_folds=10)

    # ---- R_H accumulation ----
    rh_by_genre     = defaultdict(list)   # genre -> list of R_H values
    rh_all_samples  = []                  # flat list for global stats
    n_valid         = 0
    n_skipped       = 0

    print("\n[INFO] Computing R_H for each sample...")
    for cqt, label in tqdm(test_data, desc="Computing R_H"):

        _, pred = compute_confidence(model, cqt, device)
        if pred != label:
            n_skipped += 1
            continue

        n_valid   += 1
        cqt_tensor = torch.FloatTensor(cqt[None, None, :, :]).to(device)

        _, _, M_H, M_P = hpss_separation(
            cqt, cfg.HPSS_MEDIAN_FREQ, cfg.HPSS_MEDIAN_TIME, cfg.HPSS_BETA
        )

        cam_h, cam_p, _ = compute_hgradcam(
            model, cqt_tensor, label, device, cqt, M_H, M_P
        )

        rh = compute_rh(cam_h, cam_p)
        rh_by_genre[GENRES[label]].append(rh)
        rh_all_samples.append(rh)

    print(f"\n[INFO] Valid samples   : {n_valid}")
    print(f"[INFO] Skipped (misclassified): {n_skipped}")

    # ---- Per-genre statistics ----
    print("\n" + "=" * 60)
    print("Per-Genre R_H Statistics")
    print("=" * 60)
    print(f"\n  {'Genre':<12} {'Mean R_H':>10} {'Std':>8} "
          f"{'Median':>8} {'N':>5}  {'Prior':>10}  {'Confirmed':>10}")
    print("  " + "-" * 70)

    genre_stats = {}
    for g in GENRES:
        vals   = rh_by_genre[g]
        if len(vals) == 0:
            continue
        mean_rh = float(np.mean(vals))
        std_rh  = float(np.std(vals))
        med_rh  = float(np.median(vals))

        if g in HARMONIC_PRIOR:
            prior = "Harmonic"
            confirmed = "Yes ✓" if mean_rh > cfg.RH_THRESHOLD else "No ✗"
        elif g in PERCUSSIVE_PRIOR:
            prior = "Percussive"
            confirmed = "Yes ✓" if mean_rh < cfg.RH_THRESHOLD else "No ✗"
        else:
            prior = "Mixed"
            confirmed = "N/A"

        genre_stats[g] = {
            'mean_rh':   mean_rh,
            'std_rh':    std_rh,
            'median_rh': med_rh,
            'n':         len(vals),
            'prior':     prior,
            'confirmed': confirmed,
        }
        print(f"  {g:<12} {mean_rh:>10.4f} {std_rh:>8.4f} "
              f"{med_rh:>8.4f} {len(vals):>5}  {prior:>10}  {confirmed:>10}")

    # ---- Stream assignment from data ----
    # Assign based on empirical mean R_H vs threshold.
    # This is the table consumed by Experiment 2 v1.6.
    stream_assignment = {}
    for g, stats in genre_stats.items():
        if stats['mean_rh'] > cfg.RH_THRESHOLD:
            stream = 'H'
        elif stats['mean_rh'] < cfg.RH_THRESHOLD:
            stream = 'P'
        else:
            stream = 'M'
        stream_assignment[g] = {
            'stream':  stream,
            'mean_rh': stats['mean_rh'],
            'std_rh':  stats['std_rh'],
        }

    print("\n" + "=" * 60)
    print("Stream Assignment Table  (consumed by Experiment 2 v1.6)")
    print("=" * 60)
    print(f"\n  {'Genre':<12} {'Stream':>8} {'Mean R_H':>10}  Interpretation")
    print("  " + "-" * 55)
    for g in GENRES:
        if g not in stream_assignment:
            continue
        s   = stream_assignment[g]['stream']
        rh  = stream_assignment[g]['mean_rh']
        interp = ('Harmonic saliency dominates' if s == 'H'
                  else 'Percussive saliency dominates' if s == 'P'
                  else 'Mixed')
        print(f"  {g:<12} {s:>8} {rh:>10.4f}  {interp}")

    # ---- Mann-Whitney U test ----
    # Compare R_H distributions: harmonic-prior genres vs percussive-prior genres.
    # H0: R_H distributions are identical across the two groups.
    harmonic_rh   = []
    percussive_rh = []
    for g in GENRES:
        if g in HARMONIC_PRIOR:
            harmonic_rh.extend(rh_by_genre[g])
        elif g in PERCUSSIVE_PRIOR:
            percussive_rh.extend(rh_by_genre[g])

    stat, pvalue = mannwhitneyu(harmonic_rh, percussive_rh,
                                alternative='greater')
    # alternative='greater': H1 is that harmonic-prior genres have
    # stochastically higher R_H than percussive-prior genres.

    print("\n" + "=" * 60)
    print("Mann-Whitney U Test")
    print("=" * 60)
    print(f"\n  Groups compared:")
    print(f"    Harmonic-prior  : {sorted(HARMONIC_PRIOR)}  "
          f"(n={len(harmonic_rh)})")
    print(f"    Percussive-prior: {sorted(PERCUSSIVE_PRIOR)}  "
          f"(n={len(percussive_rh)})")
    print(f"\n  H0 : R_H distributions are identical")
    print(f"  H1 : Harmonic-prior genres have stochastically higher R_H")
    print(f"\n  U statistic : {stat:.1f}")
    print(f"  p-value     : {pvalue:.6f}")
    if pvalue < 0.001:
        sig = "p < 0.001  ***  Reject H0"
    elif pvalue < 0.01:
        sig = "p < 0.01   **   Reject H0"
    elif pvalue < 0.05:
        sig = "p < 0.05   *    Reject H0"
    else:
        sig = "p >= 0.05        Fail to reject H0"
    print(f"  Result      : {sig}")

    # ---- Global R_H summary ----
    print("\n" + "=" * 60)
    print("Global R_H Summary")
    print("=" * 60)
    print(f"\n  All genres  : mean={np.mean(rh_all_samples):.4f}  "
          f"std={np.std(rh_all_samples):.4f}")
    print(f"  Harmonic group mean  : {np.mean(harmonic_rh):.4f}")
    print(f"  Percussive group mean: {np.mean(percussive_rh):.4f}")

    # ---- Box plot ----
    fig_path = os.path.join(cfg.RESULTS_DIR, 'fig_03_02_rh_boxplot.png')
    plot_rh_boxplot(rh_by_genre, stream_assignment, fig_path)

    # ---- Save JSON outputs ----
    results_path = os.path.join(cfg.RESULTS_DIR, 'exp3_rh_results.json')
    table_path   = os.path.join(cfg.RESULTS_DIR, 'table_03_02_rh_genre.json')

    full_results = {
        'config': {
            'temperature':    cfg.TEMPERATURE,
            'rh_threshold':   cfg.RH_THRESHOLD,
            'n_valid':        n_valid,
            'n_skipped':      n_skipped,
        },
        'genre_stats':        genre_stats,
        'stream_assignment':  stream_assignment,
        'mannwhitney': {
            'u_statistic':    float(stat),
            'p_value':        float(pvalue),
            'alternative':    'greater',
            'harmonic_group': sorted(HARMONIC_PRIOR),
            'percussive_group': sorted(PERCUSSIVE_PRIOR),
            'n_harmonic':     len(harmonic_rh),
            'n_percussive':   len(percussive_rh),
            'result':         sig,
        },
        'global': {
            'mean_rh':  float(np.mean(rh_all_samples)),
            'std_rh':   float(np.std(rh_all_samples)),
            'harmonic_group_mean':   float(np.mean(harmonic_rh)),
            'percussive_group_mean': float(np.mean(percussive_rh)),
        },
    }

    with open(results_path, 'w') as f:
        json.dump(full_results, f, indent=2)

    # Stream assignment table only — this is what Experiment 2 v1.6 reads
    with open(table_path, 'w') as f:
        json.dump(stream_assignment, f, indent=2)

    # ---- Save to Google Drive ----
    print("\n[INFO] Saving results to Google Drive...")
    save_to_drive(fig_path,      cfg.DRIVE_RH_BOXPLOT)
    save_to_drive(results_path,  cfg.DRIVE_RH_RESULTS)
    save_to_drive(table_path,    cfg.DRIVE_RH_TABLE)

    # --- Sync to ensure all writes are flushed ---
    print("\n[SYNC] Flushing file system buffers...")
    os.sync()
    print("[SYNC] Complete.")

    print("\n" + "=" * 60)
    print("Experiment 3 completed successfully!")
    print("=" * 60)
    print("\nNext step: use table_03_02_rh_genre.json in Experiment 2 v1.6")
    print("to evaluate faithfulness using the genre-appropriate saliency stream.")


if __name__ == "__main__":
    main()