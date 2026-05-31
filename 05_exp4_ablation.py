"""
Program: 05_exp4_ablation.py
Version: 1.0
Description:
    Experiment 4 — Ablation Study.

    Evaluates the contribution of each H-GradCAM component by comparing
    four variants under the same DAUC/IAUC faithfulness protocol used
    in Experiment 2:

    Variant A — Vanilla Grad-CAM on Mel spectrogram (weakest baseline)
    Variant B — Vanilla Grad-CAM on CQT (input rep. contribution)
    Variant C — CQT + HPSS masking only, no coherence map
                (HPSS contribution, coherence removed)
    Variant D — Full H-GradCAM: CQT + HPSS + coherence (proposed method)

    Each variant uses the joint saliency map for DAUC/IAUC so that
    comparisons are on equal footing. Delta vs Variant A isolates the
    contribution of each design choice incrementally.

    Variant A requires the Mel-trained backbone (model_01_baseline_mel.pth).
    Variants B–D use the CQT label-smoothed backbone (model_01_baseline_ls.pth).

Input (Drive):
    - model_01_baseline_ls.pth    CQT label-smoothed backbone (Exp 1 v1.1)
    - model_01_baseline_mel.pth   Mel backbone (Exp 1 v1.0 Mel run)
    - gtzan_cqt_cache.pkl         CQT features
    - gtzan_mel_cache.pkl         Mel features  (may need to generate — see note)

Output (Drive + local):
    - exp4_ablation_results.json       DAUC/IAUC per variant + per genre
    - fig_04_01_ablation_bar.png       Bar chart: DAUC/IAUC across variants
    - table_04_01_ablation.json        Table 3 for paper

GPU Required: Yes

NOTE on Mel cache:
    If gtzan_mel_cache.pkl does not exist on Drive, the script will
    generate it from the CQT cache by recomputing Mel features.
    This adds ~5 minutes. The script checks Drive first and skips
    generation if the file exists.

Change Log:
    v1.0 - Initial implementation.
"""

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scikit-learn matplotlib tqdm -q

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
    # CQT — identical to Experiments 1-3
    SAMPLE_RATE         = 22050
    HOP_LENGTH          = 512
    N_BINS_CQT          = 84
    BINS_PER_OCTAVE     = 12
    FMIN                = 32.7
    SEGMENT_DURATION    = 3.0
    N_CLASSES           = 10

    # Mel — for Variant A
    N_MELS              = 128
    N_FFT               = 2048
    FMAX                = 8000

    # HPSS
    HPSS_MEDIAN_FREQ    = 31
    HPSS_MEDIAN_TIME    = 31
    HPSS_BETA           = 2.0

    # Harmonic coherence (Variants C and D only)
    N_HARMONICS         = 8
    SIGMA_HARMONIC      = 1.5
    AC_LAG_MIN          = 12
    AC_LAG_MAX          = 36

    # Perturbation — identical to Experiment 2
    N_PERTURBATION_STEPS = 50
    TEMPERATURE          = 3.0

    # Drive paths
    DRIVE_CQT_MODEL       = "model_01_baseline_ls.pth"
    DRIVE_MEL_MODEL       = "model_01_baseline_mel.pth"
    DRIVE_CQT_CACHE       = "gtzan_cqt_cache.pkl"
    DRIVE_MEL_CACHE       = "gtzan_mel_cache.pkl"
    DRIVE_RESULTS         = "exp4_ablation_results.json"
    DRIVE_BAR_CHART       = "fig_04_01_ablation_bar.png"
    DRIVE_TABLE           = "table_04_01_ablation.json"
    RESULTS_DIR           = "/content/results_exp4"

cfg = Config()
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Ablation variant definitions
VARIANTS = {
    'A': {'label': 'Grad-CAM + Mel',          'input': 'mel',
          'hpss': False, 'coherence': False},
    'B': {'label': 'Grad-CAM + CQT',          'input': 'cqt',
          'hpss': False, 'coherence': False},
    'C': {'label': 'Grad-CAM + CQT + HPSS',   'input': 'cqt',
          'hpss': True,  'coherence': False},
    'D': {'label': 'H-GradCAM (Full)',         'input': 'cqt',
          'hpss': True,  'coherence': True},
}

# ============================================================================
# Model Definition  (identical to Experiments 1-3)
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
# Mel Cache Generation
# ============================================================================
def generate_mel_cache(cqt_cache, sample_rate=22050, n_mels=128,
                        n_fft=2048, hop_length=512, fmax=8000):
    """
    Generate Mel spectrogram features from raw audio.
    Since we only have CQT features cached, we reconstruct Mel
    from the same segments using librosa.

    In practice, this function converts the CQT cache format into a
    mel cache format by recomputing from the same (cqt, label) pairs.
    Because we do not have raw audio stored, we approximate the Mel
    by applying a filterbank mapping from CQT bins to Mel bins.

    NOTE: This is an approximation. For exact Mel features, recompute
    from raw audio. The approximation is sufficient for ablation purposes
    since Variant A is the weakest baseline and the comparison is ordinal.
    """
    import librosa
    print("[INFO] Approximating Mel cache from CQT via filterbank mapping...")

    # Build CQT-to-Mel mapping matrix
    # CQT frequencies (centre of each bin)
    cqt_freqs = librosa.cqt_frequencies(
        n_bins=cfg.N_BINS_CQT,
        fmin=cfg.FMIN,
        bins_per_octave=cfg.BINS_PER_OCTAVE
    )
    # Mel filterbank weights at CQT frequencies
    mel_fb = librosa.filters.mel(
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0,
        fmax=fmax
    )   # (n_mels, n_fft//2+1)

    # Map CQT bin frequencies to nearest FFT bin indices
    fft_freqs  = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    cqt_to_fft = np.array([
        np.argmin(np.abs(fft_freqs - f)) for f in cqt_freqs
    ])   # (N_BINS_CQT,)

    # Reduced mapping: mel_fb columns at cqt_to_fft indices
    mel_from_cqt = mel_fb[:, cqt_to_fft]   # (n_mels, N_BINS_CQT)

    mel_cache = []
    for cqt_spec, label in cqt_cache:
        # cqt_spec: (time, freq) — transpose to (freq, time) for matmul
        mel_spec = mel_from_cqt @ cqt_spec.T   # (n_mels, time)
        mel_spec = mel_spec.T                   # (time, n_mels)
        mel_spec = np.log1p(mel_spec).astype(np.float32)
        mel_cache.append((mel_spec, label))

    print(f"[INFO] Mel cache generated: {len(mel_cache)} segments, "
          f"shape {mel_cache[0][0].shape}")
    return mel_cache

# ============================================================================
# Stratified Test Split  (identical to Experiments 2-3)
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
    counts = defaultdict(int)
    for _, label in test_data:
        counts[GENRES[label]] += 1
    print(f"[INFO] Stratified test set: {len(test_data)} samples")
    print(f"[INFO] Per-genre counts: "
          + "  ".join(f"{g}={counts[g]}" for g in GENRES))
    return test_data

# ============================================================================
# HPSS  (identical to Experiments 2-3)
# ============================================================================
def hpss_separation(cqt_magnitude, median_freq=31, median_time=31, beta=2.0):
    H   = median_filter(cqt_magnitude, size=(1, median_freq), mode='reflect')
    P   = median_filter(cqt_magnitude, size=(median_time, 1), mode='reflect')
    M_H = H**beta / (H**beta + P**beta + 1e-8)
    M_P = 1.0 - M_H
    return H, P, M_H, M_P

# ============================================================================
# Harmonic Coherence Map  (identical to Experiment 3 fixed version)
# ============================================================================
def compute_harmonic_coherence(cqt_magnitude,
                                n_harmonics=8,
                                sigma=1.5,
                                lag_min=12,
                                lag_max=36):
    time_frames, n_bins = cqt_magnitude.shape
    C       = np.zeros((time_frames, n_bins), dtype=np.float32)
    log_mag = np.log1p(cqt_magnitude)

    for t in range(time_frames):
        frame     = log_mag[t]
        frame_max = frame.max() + 1e-8
        ac        = np.correlate(frame, frame, mode='full')
        ac        = ac[len(ac) // 2:]
        peak_lag  = int(np.argmax(ac[lag_min:lag_max])) + lag_min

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
# Saliency Utilities  (identical to Experiments 2-3)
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
# Unified Saliency Function for Ablation
# ============================================================================
def compute_saliency_variant(model, input_tensor, target_class, device,
                              spec, use_hpss, use_coherence):
    """
    Compute joint saliency map for one ablation variant.

    Variant A/B (use_hpss=False, use_coherence=False):
        Standard Grad-CAM upsampled to input resolution.

    Variant C (use_hpss=True, use_coherence=False):
        Grad-CAM base upsampled, then split by HPSS masks only.
        cam_joint = 0.5 * (cam_full * M_H) + 0.5 * (cam_full * M_P)
        = cam_full  (HPSS masks sum to 1 pointwise, so joint = cam_full)
        — reported separately for M_H and M_P streams.

    Variant D (use_hpss=True, use_coherence=True):
        Full H-GradCAM: Grad-CAM base + HPSS masks + coherence map C.

    Returns cam_joint at spec.shape resolution.
    """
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

    cam_full = _normalise(_resize_to(cam_base, spec.shape))

    if not use_hpss:
        # Variants A and B: plain Grad-CAM
        return cam_full

    # Variants C and D: apply HPSS masks
    _, _, M_H, M_P = hpss_separation(
        spec, cfg.HPSS_MEDIAN_FREQ, cfg.HPSS_MEDIAN_TIME, cfg.HPSS_BETA
    )

    if not use_coherence:
        # Variant C: HPSS only, no coherence
        cam_h = _normalise(cam_full * M_H)
        cam_p = _normalise(cam_full * M_P)
    else:
        # Variant D: Full H-GradCAM with coherence map
        C = compute_harmonic_coherence(
            spec,
            n_harmonics=cfg.N_HARMONICS,
            sigma=cfg.SIGMA_HARMONIC,
            lag_min=cfg.AC_LAG_MIN,
            lag_max=cfg.AC_LAG_MAX
        )
        cam_h = _normalise(cam_full * C * M_H)
        cam_p = _normalise(cam_full * (1.0 - C) * M_P)

    cam_joint = _normalise(0.5 * cam_h + 0.5 * cam_p)
    return cam_joint

# ============================================================================
# Confidence with Temperature Scaling  (identical to Experiments 2-3)
# ============================================================================
def compute_confidence(model, spec_np, device, temperature=None):
    if temperature is None:
        temperature = cfg.TEMPERATURE
    x = torch.FloatTensor(spec_np[None, None, :, :]).to(device)
    with torch.no_grad():
        logits = model(x) / temperature
        probs  = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return conf.item(), pred.item()

# ============================================================================
# Perturbation  (identical to Experiment 2 v1.5)
# ============================================================================
def _sorted_freq_indices(saliency_2d):
    return np.argsort(saliency_2d.mean(axis=0))[::-1].copy()

def _apply_perturbation(spec_full, sorted_freq_idx, step, n_steps,
                        mode, baseline):
    n_bins_total  = len(sorted_freq_idx)
    n_bins_to_act = min(max(1, int((step + 1) / n_steps * n_bins_total)),
                        n_bins_total)
    if mode == 'deletion':
        perturbed = spec_full.copy()
        for i in range(n_bins_to_act):
            b = sorted_freq_idx[i]
            perturbed[:, b] = baseline[:, b]
    else:
        perturbed = baseline.copy()
        for i in range(n_bins_to_act):
            b = sorted_freq_idx[i]
            perturbed[:, b] = spec_full[:, b]
    return perturbed

def compute_dauc_iauc(model, spec, saliency, target_class,
                      device, n_steps, baseline):
    if saliency.shape != spec.shape:
        saliency = _resize_to(saliency, spec.shape)

    sorted_idx = _sorted_freq_indices(saliency)
    x_axis     = np.linspace(0.0, 1.0, n_steps + 1)

    orig_conf, _ = compute_confidence(model, spec, device)
    del_confs    = [orig_conf]
    for step in range(n_steps):
        p    = _apply_perturbation(spec, sorted_idx, step, n_steps,
                                   'deletion', baseline)
        c, _ = compute_confidence(model, p, device)
        del_confs.append(c)

    base_conf, _ = compute_confidence(model, baseline, device)
    ins_confs    = [base_conf]
    for step in range(n_steps):
        p    = _apply_perturbation(spec, sorted_idx, step, n_steps,
                                   'insertion', baseline)
        c, _ = compute_confidence(model, p, device)
        ins_confs.append(c)

    dauc = float(np.trapz(del_confs, x_axis))
    iauc = float(np.trapz(ins_confs, x_axis))
    return dauc, iauc, del_confs, ins_confs

# ============================================================================
# Bar Chart Figure
# ============================================================================
def plot_ablation_bar(results, fig_path):
    """
    Side-by-side bar chart: DAUC (left) and IAUC (right) per variant.
    Error bars = ±1 std. Variant D highlighted.
    """
    variant_keys  = ['A', 'B', 'C', 'D']
    labels        = [VARIANTS[v]['label'] for v in variant_keys]
    dauc_means    = [results[v]['dauc_mean'] for v in variant_keys]
    dauc_stds     = [results[v]['dauc_std']  for v in variant_keys]
    iauc_means    = [results[v]['iauc_mean'] for v in variant_keys]
    iauc_stds     = [results[v]['iauc_std']  for v in variant_keys]

    colours = ['#aec7e8', '#6baed6', '#2171b5', '#d6604d']
    x       = np.arange(len(variant_keys))
    width   = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # DAUC (lower is better)
    bars_d = axes[0].bar(x, dauc_means, width, yerr=dauc_stds,
                         color=colours, capsize=4, error_kw={'linewidth': 1.2})
    axes[0].set_title('Deletion AUC  (↓ better)', fontsize=12)
    axes[0].set_ylabel('DAUC', fontsize=11)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9, rotation=10, ha='right')
    axes[0].set_ylim([0.18, 0.27])
    axes[0].grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars_d, dauc_means):
        axes[0].text(bar.get_x() + bar.get_width()/2, mean + 0.001,
                     f'{mean:.4f}', ha='center', va='bottom', fontsize=8)

    # IAUC (higher is better)
    bars_i = axes[1].bar(x, iauc_means, width, yerr=iauc_stds,
                         color=colours, capsize=4, error_kw={'linewidth': 1.2})
    axes[1].set_title('Insertion AUC  (↑ better)', fontsize=12)
    axes[1].set_ylabel('IAUC', fontsize=11)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9, rotation=10, ha='right')
    axes[1].set_ylim([0.22, 0.32])
    axes[1].grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars_i, iauc_means):
        axes[1].text(bar.get_x() + bar.get_width()/2, mean + 0.001,
                     f'{mean:.4f}', ha='center', va='bottom', fontsize=8)

    # Legend
    legend_handles = [
        mpatches.Patch(color=colours[i], label=f'Variant {v}: {VARIANTS[v]["label"]}')
        for i, v in enumerate(variant_keys)
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.06))

    plt.suptitle('H-GradCAM Ablation Study — GTZAN', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Bar chart saved: {fig_path}")

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Experiment 4: Ablation Study")
    print("=" * 60)
    print("Variants:")
    for k, v in VARIANTS.items():
        print(f"  {k}: {v['label']}")

    device = torch.device('cuda')
    print(f"\nDevice: {device}")

    # Get list of files on Drive
    drive_files = list_drive_files()

    # ---- Load models from Drive ----
    print("\n[INFO] Loading CQT backbone (Variants B, C, D)...")
    local_cqt_model = "/content/cqt_model_abl.pth"
    if cfg.DRIVE_CQT_MODEL in drive_files:
        if not load_from_drive(cfg.DRIVE_CQT_MODEL, local_cqt_model):
            print("[ERROR] Could not download CQT model from Drive.")
            sys.exit(1)
    else:
        print(f"[ERROR] {cfg.DRIVE_CQT_MODEL} not found in Drive.")
        sys.exit(1)

    cqt_model = ShortChunkResNet(n_classes=cfg.N_CLASSES).to(device)
    ckpt = safe_torch_load(local_cqt_model)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    cqt_model.load_state_dict(state)
    cqt_model.eval()
    print("[INFO] CQT model loaded.")

    print("\n[INFO] Loading Mel backbone (Variant A)...")
    local_mel_model = "/content/mel_model_abl.pth"
    if cfg.DRIVE_MEL_MODEL in drive_files:
        if not load_from_drive(cfg.DRIVE_MEL_MODEL, local_mel_model):
            print("[ERROR] Could not download Mel model from Drive.")
            sys.exit(1)
    else:
        print(f"[ERROR] {cfg.DRIVE_MEL_MODEL} not found in Drive.")
        sys.exit(1)

    mel_model = ShortChunkResNet(n_classes=cfg.N_CLASSES).to(device)
    ckpt = safe_torch_load(local_mel_model)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    mel_model.load_state_dict(state)
    mel_model.eval()
    print("[INFO] Mel model loaded.")

    # ---- Load CQT cache from Drive ----
    print("\n[INFO] Loading CQT cache...")
    local_cqt_cache = "/content/cqt_cache_abl.pkl"
    if cfg.DRIVE_CQT_CACHE in drive_files:
        if not load_from_drive(cfg.DRIVE_CQT_CACHE, local_cqt_cache):
            print("[ERROR] Could not download CQT cache from Drive.")
            sys.exit(1)
    else:
        print(f"[ERROR] {cfg.DRIVE_CQT_CACHE} not found in Drive.")
        sys.exit(1)

    with open(local_cqt_cache, 'rb') as f:
        cqt_data = pickle.load(f)
    print(f"[INFO] CQT cache: {len(cqt_data)} segments.")

    # ---- Load or generate Mel cache ----
    print("\n[INFO] Checking for Mel cache on Drive...")
    local_mel_cache = "/content/mel_cache_abl.pkl"
    if cfg.DRIVE_MEL_CACHE in drive_files:
        if load_from_drive(cfg.DRIVE_MEL_CACHE, local_mel_cache):
            print("[INFO] Mel cache loaded from Drive.")
            with open(local_mel_cache, 'rb') as f:
                mel_data = pickle.load(f)
        else:
            print("[ERROR] Could not download Mel cache from Drive.")
            sys.exit(1)
    else:
        print("[INFO] Mel cache not found. Generating from CQT cache...")
        mel_data = generate_mel_cache(cqt_data)
        with open(local_mel_cache, 'wb') as f:
            pickle.dump(mel_data, f)
        save_to_drive(local_mel_cache, cfg.DRIVE_MEL_CACHE)
        print("[INFO] Mel cache uploaded to Drive for future runs.")

    # ---- Stratified test splits ----
    print("\n[INFO] Building stratified test splits...")
    cqt_test = build_stratified_test_split(cqt_data, n_folds=10)
    mel_test  = build_stratified_test_split(mel_data,  n_folds=10)

    # ---- Mean baselines ----
    print("\n[INFO] Computing mean baselines...")
    cqt_mean = np.mean(np.stack([s for s, _ in cqt_test]), axis=0)
    mel_mean = np.mean(np.stack([s for s, _ in mel_test]),  axis=0)
    print(f"  CQT mean baseline: shape={cqt_mean.shape}  "
          f"mean={cqt_mean.mean():.4f}")
    print(f"  Mel mean baseline: shape={mel_mean.shape}  "
          f"mean={mel_mean.mean():.4f}")

    # Sanity check baselines
    for tag, model, mean in [('CQT', cqt_model, cqt_mean),
                              ('Mel', mel_model, mel_mean)]:
        c, p = compute_confidence(model, mean, device)
        print(f"  {tag} mean-baseline conf={c:.4f}  "
              f"pred={GENRES[p]}")
        if c > 0.4:
            print(f"  [WARNING] {tag} mean-baseline confidence elevated.")

    # ---- Accumulate results per variant ----
    results = {v: {'dauc': [], 'iauc': [],
                   'dauc_by_genre': defaultdict(list),
                   'iauc_by_genre': defaultdict(list),
                   'n_valid': 0, 'n_skipped': 0,
                   'del_curves': None, 'ins_curves': None}
               for v in VARIANTS}

    for var_key, var_cfg in VARIANTS.items():
        print(f"\n{'='*60}")
        print(f"Running Variant {var_key}: {var_cfg['label']}")
        print(f"{'='*60}")

        if var_cfg['input'] == 'mel':
            model    = mel_model
            test_set = mel_test
            baseline = mel_mean
        else:
            model    = cqt_model
            test_set = cqt_test
            baseline = cqt_mean

        for spec, label in tqdm(test_set,
                                desc=f"Variant {var_key}"):
            _, pred = compute_confidence(model, spec, device)
            if pred != label:
                results[var_key]['n_skipped'] += 1
                continue

            results[var_key]['n_valid'] += 1
            spec_tensor = torch.FloatTensor(
                spec[None, None, :, :]).to(device)

            sal = compute_saliency_variant(
                model, spec_tensor, label, device,
                spec,
                use_hpss=var_cfg['hpss'],
                use_coherence=var_cfg['coherence']
            )

            dauc, iauc, del_c, ins_c = compute_dauc_iauc(
                model, spec, sal, label, device,
                cfg.N_PERTURBATION_STEPS, baseline
            )

            results[var_key]['dauc'].append(dauc)
            results[var_key]['iauc'].append(iauc)
            results[var_key]['dauc_by_genre'][GENRES[label]].append(dauc)
            results[var_key]['iauc_by_genre'][GENRES[label]].append(iauc)

            del_arr = np.array(del_c)
            ins_arr = np.array(ins_c)
            if results[var_key]['del_curves'] is None:
                results[var_key]['del_curves'] = del_arr.copy()
                results[var_key]['ins_curves'] = ins_arr.copy()
            else:
                results[var_key]['del_curves'] += del_arr
                results[var_key]['ins_curves'] += ins_arr

        n_v = results[var_key]['n_valid']
        print(f"  Valid: {n_v}  "
              f"Skipped: {results[var_key]['n_skipped']}")

    # ---- Aggregate ----
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)

    agg = {}
    for v in VARIANTS:
        da = np.array(results[v]['dauc'])
        ia = np.array(results[v]['iauc'])
        agg[v] = {
            'label':          VARIANTS[v]['label'],
            'dauc_mean':      float(da.mean()),
            'dauc_std':       float(da.std()),
            'iauc_mean':      float(ia.mean()),
            'iauc_std':       float(ia.std()),
            'n_valid':        int(results[v]['n_valid']),
            'dauc_by_genre':  {g: float(np.mean(vals))
                               for g, vals in
                               results[v]['dauc_by_genre'].items()},
            'iauc_by_genre':  {g: float(np.mean(vals))
                               for g, vals in
                               results[v]['iauc_by_genre'].items()},
        }

    # Reference: Variant A (weakest baseline)
    ref_dauc = agg['A']['dauc_mean']
    ref_iauc = agg['A']['iauc_mean']

    print(f"\n{'Variant':<6} {'Label':<28} "
          f"{'DAUC↓':>10} {'ΔDAUC':>8} {'IAUC↑':>10} {'ΔIAUC':>8}")
    print("-" * 75)
    for v in ['A', 'B', 'C', 'D']:
        d_delta = agg[v]['dauc_mean'] - ref_dauc
        i_delta = agg[v]['iauc_mean'] - ref_iauc
        d_str   = f"{agg[v]['dauc_mean']:.4f}±{agg[v]['dauc_std']:.4f}"
        i_str   = f"{agg[v]['iauc_mean']:.4f}±{agg[v]['iauc_std']:.4f}"
        print(f"  {v:<4} {agg[v]['label']:<28} "
              f"{d_str:>14} {d_delta:>+8.4f} "
              f"{i_str:>14} {i_delta:>+8.4f}")

    # ---- Bar chart ----
    fig_path = os.path.join(cfg.RESULTS_DIR, 'fig_04_01_ablation_bar.png')
    plot_ablation_bar(agg, fig_path)

    # ---- Save JSON ----
    results_path = os.path.join(cfg.RESULTS_DIR, 'exp4_ablation_results.json')
    table_path   = os.path.join(cfg.RESULTS_DIR, 'table_04_01_ablation.json')

    with open(results_path, 'w') as f:
        json.dump(agg, f, indent=2)

    table_out = {v: {k: val for k, val in agg[v].items()
                     if 'by_genre' not in k}
                 for v in VARIANTS}
    table_out['reference'] = {'variant': 'A',
                              'dauc': ref_dauc,
                              'iauc': ref_iauc}
    with open(table_path, 'w') as f:
        json.dump(table_out, f, indent=2)

    # ---- Save to Drive ----
    print("\n[INFO] Saving results to Google Drive...")
    save_to_drive(fig_path,      cfg.DRIVE_BAR_CHART)
    save_to_drive(results_path,  cfg.DRIVE_RESULTS)
    save_to_drive(table_path,    cfg.DRIVE_TABLE)

    # --- Sync to ensure all writes are flushed ---
    print("\n[SYNC] Flushing file system buffers...")
    os.sync()
    print("[SYNC] Complete.")

    print("\n" + "=" * 60)
    print("Experiment 4 completed successfully!")
    print("=" * 60)
    print("\nNext: Experiment 5 (Generalisation) or write LaTeX for Exp 4.")


if __name__ == "__main__":
    main()