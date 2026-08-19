# Program: 08_qualitative_saliency_maps.py
# Version: 1.0
# Experiment 7 (Reviewer Response) — Qualitative Saliency Map Visualisation
#
# Addresses Reviewer 1: "A method whose sole contribution is decomposed
# L_H/L_P maps should show what those maps look like. There are no
# qualitative examples anywhere in the paper."
#
# For six representative GTZAN tracks (two per acoustic category:
# harmonic-dominant, percussive-dominant, mixed), generates a three-panel
# figure per track showing:
#   Panel 1: Original CQT spectrogram
#   Panel 2: Harmonic saliency map L_H (H-GradCAM)
#   Panel 3: Percussive saliency map L_P (H-GradCAM)
#
# Track selection is deterministic: first correctly-classified test sample
# per genre from the stratified split, for genres:
#   Harmonic-dominant : classical, jazz
#   Percussive-dominant: metal, hiphop
#   Mixed             : blues, reggae
#
# Input  (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
# Output (PROJECT_DIR): fig_07_01_saliency_maps.png, exp7_track_metadata.json
#
# GPU Required: Yes
#
# Change Log:
#   v1.0 - Initial implementation (reviewer response)

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy matplotlib scipy tqdm -q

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
import matplotlib.gridspec as gridspec
from scipy.ndimage import median_filter, zoom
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
# Mount Drive  (not used for computation — mounted for consistency)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# PROJECT_DIR Configuration
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"
MAX_RETRIES = 3
TIMEOUT_SECONDS = 60

# ============================================================================
# Google Drive Helpers  (identical to Program 07)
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
                  f"({local_size/1e6:.1f} MB), skipping.")
            return True
        print(f"[PROJECT_DIR] Size mismatch — re-copying.")
    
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
            print(f"[PROJECT_DIR] download attempt {attempt}/{MAX_RETRIES} "
                  f"failed: {e}")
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
LOCAL_DIR   = "/content/exp08"
MODEL_LOCAL = f"{LOCAL_DIR}/model_01_baseline_ls.pth"
CACHE_LOCAL = f"{LOCAL_DIR}/gtzan_cqt_cache.pkl"
RESULTS_DIR = f"{LOCAL_DIR}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Track categories for qualitative visualisation
# Keys are genre names; values are display labels and category
SELECTED_GENRES = {
    'classical': {'label': 'Classical', 'category': 'Harmonic-dominant'},
    'jazz':      {'label': 'Jazz',      'category': 'Harmonic-dominant'},
    'metal':     {'label': 'Metal',     'category': 'Percussive-dominant'},
    'hiphop':    {'label': 'Hip-Hop',   'category': 'Percussive-dominant'},
    'blues':     {'label': 'Blues',     'category': 'Mixed'},
    'reggae':    {'label': 'Reggae',    'category': 'Mixed'},
}

# Display order: harmonic first, then percussive, then mixed
DISPLAY_ORDER = ['classical', 'jazz', 'metal', 'hiphop', 'blues', 'reggae']

TEMPERATURE      = 3.0
HPSS_MEDIAN_FREQ = 31
HPSS_MEDIAN_TIME = 31
HPSS_BETA        = 2.0

# ============================================================================
# Model Definition  (identical to Programs 07 and Experiments 1-5)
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
# Signal Processing
# ============================================================================
def hpss_masks(cqt):
    H   = median_filter(cqt, size=(1, HPSS_MEDIAN_FREQ), mode='reflect')
    P   = median_filter(cqt, size=(HPSS_MEDIAN_TIME, 1), mode='reflect')
    M_H = H**HPSS_BETA / (H**HPSS_BETA + P**HPSS_BETA + 1e-8)
    M_P = 1.0 - M_H
    return M_H, M_P

def _normalise(cam):
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(cam)

def _resize_to(sal, target):
    if sal.shape == target:
        return sal
    return zoom(sal,
                (target[0]/sal.shape[0], target[1]/sal.shape[1]),
                order=1)

# ============================================================================
# H-GradCAM  (Option A — identical to Experiment 2 v1.5 and Program 07)
# ============================================================================
def compute_hgradcam(model, cqt, label, device):
    # Returns cam_h, cam_p, cam_joint — all at cqt.shape resolution
    M_H, M_P = hpss_masks(cqt)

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
    cam_h     = _normalise(cam_full * M_H)
    cam_p     = _normalise(cam_full * M_P)
    cam_joint = _normalise(0.5 * cam_h + 0.5 * cam_p)
    return cam_h, cam_p, cam_joint, M_H, M_P

def predict(model, cqt, device):
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x) / TEMPERATURE, dim=1)
    conf = probs.max().item()
    pred = probs.argmax(dim=1).item()
    return pred, conf

# ============================================================================
# Stratified Test Split  (identical to Programs 07 and Experiments 2-5)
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
# Sample Selection
# ============================================================================
def select_representative_samples(test_data, model, device):
    # For each target genre, find the FIRST correctly classified sample
    # with the highest confidence — deterministic and reproducible
    selected = {}
    for cqt, label in test_data:
        genre = GENRES[label]
        if genre not in SELECTED_GENRES:
            continue
        if genre in selected:
            continue
        pred, conf = predict(model, cqt, device)
        if pred == label:
            selected[genre] = {
                'cqt':   cqt,
                'label': label,
                'conf':  conf,
            }
        if len(selected) == len(SELECTED_GENRES):
            break

    missing = set(SELECTED_GENRES.keys()) - set(selected.keys())
    if missing:
        print(f"[WARNING] Could not find correctly classified samples "
              f"for: {missing}. Searching remaining test set...")
        for cqt, label in test_data:
            genre = GENRES[label]
            if genre not in missing:
                continue
            pred, conf = predict(model, cqt, device)
            if pred == label:
                selected[genre] = {'cqt': cqt, 'label': label, 'conf': conf}
                missing.discard(genre)
            if not missing:
                break

    return selected

# ============================================================================
# Figure Generation
# ============================================================================
def plot_saliency_maps(selected, model, device, fig_path):
    # 6 rows (one per genre) x 3 columns (CQT | L_H | L_P)
    # Rows ordered: classical, jazz | metal, hiphop | blues, reggae
    n_rows   = len(DISPLAY_ORDER)
    n_cols   = 3
    col_titles = [
        'CQT Spectrogram',
        r'Harmonic Saliency $L_H^c$',
        r'Percussive Saliency $L_P^c$',
    ]

    fig = plt.figure(figsize=(12, 2.8 * n_rows))
    gs  = gridspec.GridSpec(n_rows, n_cols,
                            hspace=0.45, wspace=0.08,
                            left=0.08, right=0.92)

    # Category divider lines between row groups
    category_breaks = [0, 2, 4]  # row indices where categories start

    metadata = {}

    for row_idx, genre in enumerate(DISPLAY_ORDER):
        if genre not in selected:
            print(f"[WARNING] No sample for {genre} — skipping row.")
            continue

        info  = selected[genre]
        cqt   = info['cqt']
        label = info['label']
        conf  = info['conf']

        cam_h, cam_p, _, M_H, M_P = compute_hgradcam(
            model, cqt, label, device)

        # Compute R_H for this sample
        l1_h  = float(cam_h.sum())
        l1_p  = float(cam_p.sum())
        denom = l1_h + l1_p
        rh    = l1_h / denom if denom > 1e-8 else 0.5

        meta = SELECTED_GENRES[genre]
        row_label = (f"{meta['label']}\n"
                     f"({meta['category']}, conf={conf:.2f}, "
                     f"$R_H$={rh:.3f})")

        metadata[genre] = {
            'category': meta['category'],
            'conf':     conf,
            'r_h':      rh,
            'l1_h':     l1_h,
            'l1_p':     l1_p,
        }

        # CQT spectrogram
        ax0 = fig.add_subplot(gs[row_idx, 0])
        im0 = ax0.imshow(cqt.T, origin='lower', aspect='auto',
                         cmap='magma', interpolation='nearest')
        ax0.set_ylabel('', fontsize=8.5)
        ##

        ##
        gs_top    = 0.93   # matches title space
        gs_bottom = 0.04   # matches bottom margin
        y_pos = gs_bottom + (gs_top - gs_bottom) * \
                (n_rows - row_idx - 0.5) / n_rows
        fig.text(0.067, y_pos,
                 row_label, fontsize=7.5, ha='center', va='center',
                 rotation=0, multialignment='center',
                 clip_on=False)
        ##
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=10, pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])
        plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

        # L_H harmonic saliency
        ax1 = fig.add_subplot(gs[row_idx, 1])
        im1 = ax1.imshow(cam_h.T, origin='lower', aspect='auto',
                         cmap='Blues', interpolation='nearest',
                         vmin=0, vmax=1)
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=10, pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

        # L_P percussive saliency
        ax2 = fig.add_subplot(gs[row_idx, 2])
        im2 = ax2.imshow(cam_p.T, origin='lower', aspect='auto',
                         cmap='Reds', interpolation='nearest',
                         vmin=0, vmax=1)
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=10, pad=6)
        ax2.set_xticks([]); ax2.set_yticks([])
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Category section labels on the left margin
    
    category_labels = [
        ('Harmonic-dominant', 0.83),
        ('Percussive-dominant', 0.52),
        ('Mixed', 0.21),
    ]
    for cat_label, y_pos in category_labels:
        fig.text(0.002, y_pos, cat_label,
                 fontsize=9, fontweight='bold',
                 rotation=90, va='center', ha='center',
                 color='#444444',
                 bbox=dict(boxstyle='round,pad=0.2',
                           facecolor='#f0f0f0',
                           edgecolor='#aaaaaa',
                           linewidth=0.8))
                           
                           
    fig.suptitle(
        'H-GradCAM Qualitative Results: Harmonic and Percussive '
        'Saliency Decomposition\n'
        '(GTZAN test set, 3-second CQT segments, T=3.0)',
        fontsize=11, y=0.995
    )

    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saliency map figure saved: {fig_path}")
    return metadata

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Program 08: Qualitative Saliency Map Visualisation")
    print("Reviewer response — show L_H and L_P maps")
    print("=" * 60)

    device = torch.device('cuda')

    # ---- Download model ----
    print("\n[INFO] Copying model from PROJECT_DIR...")
    ok = copy_from_project("model_01_baseline_ls.pth", MODEL_LOCAL)
    if not ok:
        print("[ERROR] model_01_baseline_ls.pth not found in PROJECT_DIR.")
        sys.exit(1)

    model = ShortChunkResNet().to(device)
    ckpt  = torch.load(MODEL_LOCAL, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) \
        if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    print("[INFO] Model loaded.")

    # ---- Download CQT cache ----
    print("\n[INFO] Copying CQT cache from PROJECT_DIR...")
    ok = copy_from_project("gtzan_cqt_cache.pkl", CACHE_LOCAL)
    if not ok:
        print("[ERROR] gtzan_cqt_cache.pkl not found in PROJECT_DIR.")
        sys.exit(1)

    with open(CACHE_LOCAL, 'rb') as f:
        all_data = pickle.load(f)
    print(f"[INFO] Cache loaded: {len(all_data)} segments")

    # ---- Stratified split and sample selection ----
    test_data = stratified_test_split(all_data)
    print(f"[INFO] Test set: {len(test_data)} samples")

    print("\n[INFO] Selecting representative samples...")
    selected = select_representative_samples(test_data, model, device)

    print(f"[INFO] Selected {len(selected)} samples:")
    for g, info in selected.items():
        print(f"  {g:<12} conf={info['conf']:.3f}")

    # ---- Generate figure ----
    print("\n[INFO] Computing H-GradCAM and generating figure...")
    fig_path = os.path.join(RESULTS_DIR, 'fig_07_01_saliency_maps.png')
    metadata = plot_saliency_maps(selected, model, device, fig_path)

    # ---- Print per-sample summary ----
    print("\n" + "=" * 60)
    print("Per-Sample R_H Summary")
    print("=" * 60)
    print(f"\n  {'Genre':<12} {'Category':<22} "
          f"{'Conf':>6} {'R_H':>7}  Dominant stream")
    print("  " + "-" * 62)
    for g in DISPLAY_ORDER:
        if g not in metadata:
            continue
        m  = metadata[g]
        dominant = "Harmonic" if m['r_h'] > 0.5 else "Percussive"
        print(f"  {g:<12} {m['category']:<22} "
              f"{m['conf']:>6.3f} {m['r_h']:>7.4f}  {dominant}")

    # ---- Save metadata ----
    meta_path = os.path.join(RESULTS_DIR, 'exp7_track_metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n[INFO] Metadata saved: {meta_path}")

    # ---- Upload to PROJECT_DIR ----
    print("\n[INFO] Copying to PROJECT_DIR...")
    copy_to_project(fig_path,   'fig_07_01_saliency_maps.png')
    copy_to_project(meta_path,  'exp7_track_metadata.json')

    print("\n" + "=" * 60)
    print("Program 08 completed successfully!")
    print("=" * 60)
    print(f"\n  PROJECT_DIR outputs: {PROJECT_DIR}")
    print(f"    fig_07_01_saliency_maps.png")
    print(f"    exp7_track_metadata.json")


if __name__ == "__main__":
    main()