# Program: 10_lambda_sweep.py
# Version: 1.0
# Experiment 9 (Reviewer Response) — Lambda Sensitivity Sweep
#
# Addresses Reviewer 1: "lambda=0.5 in Equation 7 is arbitrary
# and unablated."
#
# Computes joint map DAUC and IAUC for lambda in {0.0, 0.25, 0.5,
# 0.75, 1.0} on the GTZAN stratified test set.
#
# lambda=0.0 → joint map = L_P only (percussive stream)
# lambda=0.5 → equal mix (default H-GradCAM)
# lambda=1.0 → joint map = L_H only (harmonic stream)
#
# If DAUC and IAUC are flat across lambda values, the method is
# robust to this choice and the default lambda=0.5 is justified.
#
# Input  (PROJECT_DIR): model_01_baseline_ls.pth, gtzan_cqt_cache.pkl
# Output (PROJECT_DIR): exp9_lambda_sweep.json, fig_09_01_lambda_sweep.png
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
from scipy.ndimage import median_filter, zoom
from scipy.stats import sem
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
# Mount Drive
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# PROJECT_DIR Configuration  (identical to Programs 07-09)
# ============================================================================
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"
MAX_RETRIES = 3
TIMEOUT_SECONDS = 60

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
LOCAL_DIR   = "/content/exp10"
MODEL_LOCAL = f"{LOCAL_DIR}/model_01_baseline_ls.pth"
CACHE_LOCAL = f"{LOCAL_DIR}/gtzan_cqt_cache.pkl"
RESULTS_DIR = f"{LOCAL_DIR}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

LAMBDA_VALUES    = [0.0, 0.25, 0.5, 0.75, 1.0]
TEMPERATURE      = 3.0
N_STEPS          = 50
HPSS_MEDIAN_FREQ = 31
HPSS_MEDIAN_TIME = 31
HPSS_BETA        = 2.0

# ============================================================================
# Model  (identical to Programs 07-09)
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
# Signal Processing  (identical to Programs 07-09)
# ============================================================================
def hpss_masks(cqt):
    H   = median_filter(cqt, size=(1, HPSS_MEDIAN_FREQ), mode='reflect')
    P   = median_filter(cqt, size=(HPSS_MEDIAN_TIME, 1), mode='reflect')
    M_H = H**HPSS_BETA / (H**HPSS_BETA + P**HPSS_BETA + 1e-8)
    return M_H, 1.0 - M_H

def _normalise(cam):
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(cam)

def _resize_to(sal, target):
    if sal.shape == target:
        return sal
    return zoom(sal,
                (target[0]/sal.shape[0], target[1]/sal.shape[1]),
                order=1)

def compute_saliency(model, cqt, label, device, lam):
    # Compute H-GradCAM joint map for given lambda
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
    cam_full = _normalise(_resize_to(cam_base, cqt.shape))
    cam_h    = _normalise(cam_full * M_H)
    cam_p    = _normalise(cam_full * M_P)
    # Joint map with current lambda
    return _normalise(lam * cam_h + (1.0 - lam) * cam_p)

def predict(model, cqt, device):
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x) / TEMPERATURE, dim=1)
    return probs.argmax(dim=1).item()

def compute_dauc_iauc(model, cqt, sal, label, baseline, device):
    if sal.shape != cqt.shape:
        sal = _resize_to(sal, cqt.shape)
    freq_order = np.argsort(sal.mean(axis=0))[::-1].copy()
    n_bins     = len(freq_order)
    x_ax       = np.linspace(0, 1, N_STEPS + 1)
    orig_c     = predict_conf(model, cqt, device)
    base_c     = predict_conf(model, baseline, device)
    del_c = [orig_c]
    ins_c = [base_c]
    for step in range(N_STEPS):
        n_act = min(max(1, int((step+1)/N_STEPS * n_bins)), n_bins)
        d = cqt.copy()
        ins = baseline.copy()
        for i in range(n_act):
            b = freq_order[i]
            d[:, b]   = baseline[:, b]
            ins[:, b] = cqt[:, b]
        del_c.append(predict_conf(model, d,   device))
        ins_c.append(predict_conf(model, ins, device))
    return float(np.trapz(del_c, x_ax)), float(np.trapz(ins_c, x_ax))

def predict_conf(model, cqt, device):
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x) / TEMPERATURE, dim=1)
    return probs.max().item()

# ============================================================================
# Stratified Test Split  (identical to Programs 07-09)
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
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Program 10: Lambda Sensitivity Sweep")
    print("Reviewer response — robustness of lambda=0.5 choice")
    print("=" * 60)
    print(f"Lambda values tested: {LAMBDA_VALUES}")

    device = torch.device('cuda')

    # ---- Download inputs ----
    print("\n[INFO] Copying model from PROJECT_DIR...")
    if not copy_from_project("model_01_baseline_ls.pth", MODEL_LOCAL):
        print("[ERROR] Model not found in PROJECT_DIR."); sys.exit(1)

    model = ShortChunkResNet().to(device)
    ckpt  = torch.load(MODEL_LOCAL, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) \
        if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    print("[INFO] Model loaded.")

    print("\n[INFO] Copying CQT cache from PROJECT_DIR...")
    if not copy_from_project("gtzan_cqt_cache.pkl", CACHE_LOCAL):
        print("[ERROR] Cache not found in PROJECT_DIR."); sys.exit(1)

    with open(CACHE_LOCAL, 'rb') as f:
        all_data = pickle.load(f)

    test_data = stratified_test_split(all_data)
    print(f"[INFO] Test set: {len(test_data)} samples")

    # ---- Mean baseline ----
    mean_cqt = np.mean(np.stack([c for c, _ in test_data]), axis=0)
    print(f"[INFO] Mean baseline: shape={mean_cqt.shape}  "
          f"mean={mean_cqt.mean():.4f}")

    # ---- Sweep ----
    results = {lam: {'dauc': [], 'iauc': []} for lam in LAMBDA_VALUES}
    n_valid   = 0
    n_skipped = 0

    for cqt, label in tqdm(test_data, desc="Lambda sweep"):
        if predict(model, cqt, device) != label:
            n_skipped += 1
            continue
        n_valid += 1

        for lam in LAMBDA_VALUES:
            sal = compute_saliency(model, cqt, label, device, lam)
            da, ia = compute_dauc_iauc(
                model, cqt, sal, label, mean_cqt, device)
            results[lam]['dauc'].append(da)
            results[lam]['iauc'].append(ia)

    print(f"\n[INFO] Valid: {n_valid}  Skipped: {n_skipped}")

    # ---- Aggregate ----
    print("\n" + "=" * 60)
    print("Lambda Sweep Results")
    print("=" * 60)
    print(f"\n  {'Lambda':>8} {'DAUC↓':>12} {'IAUC↑':>12}")
    print("  " + "-" * 36)

    agg = {}
    for lam in LAMBDA_VALUES:
        da_arr = np.array(results[lam]['dauc'])
        ia_arr = np.array(results[lam]['iauc'])
        da_m   = float(da_arr.mean())
        da_s   = float(da_arr.std())
        ia_m   = float(ia_arr.mean())
        ia_s   = float(ia_arr.std())
        agg[lam] = {'dauc_mean': da_m, 'dauc_std': da_s,
                    'iauc_mean': ia_m, 'iauc_std': ia_s,
                    'n': int(n_valid)}
        marker = '  ← default' if lam == 0.5 else ''
        print(f"  {lam:>8.2f} "
              f"{da_m:.4f}±{da_s:.4f}  "
              f"{ia_m:.4f}±{ia_s:.4f}{marker}")

    # ---- Check flatness ----
    dauc_range = max(v['dauc_mean'] for v in agg.values()) - \
                 min(v['dauc_mean'] for v in agg.values())
    iauc_range = max(v['iauc_mean'] for v in agg.values()) - \
                 min(v['iauc_mean'] for v in agg.values())
    print(f"\n  DAUC range across lambda values: {dauc_range:.4f}")
    print(f"  IAUC range across lambda values: {iauc_range:.4f}")
    if dauc_range < 0.005 and iauc_range < 0.005:
        conclusion = ("FLAT: DAUC and IAUC vary by less than 0.005 across "
                      "all lambda values. lambda=0.5 is justified as the "
                      "method is robust to this mixing parameter.")
    else:
        conclusion = ("SENSITIVE: DAUC or IAUC varies by more than 0.005 "
                      "across lambda values. Report the range and note "
                      "that lambda=0.5 is the symmetric default.")
    print(f"  Conclusion: {conclusion}")

    # ---- Figure ----
    lambdas   = LAMBDA_VALUES
    dauc_means = [agg[l]['dauc_mean'] for l in lambdas]
    dauc_stds  = [agg[l]['dauc_std']  for l in lambdas]
    iauc_means = [agg[l]['iauc_mean'] for l in lambdas]
    iauc_stds  = [agg[l]['iauc_std']  for l in lambdas]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, means, stds, ylabel, title, better in [
        (axes[0], dauc_means, dauc_stds,
         'DAUC', 'Deletion AUC vs $\\lambda$  (↓ better)', 'lower'),
        (axes[1], iauc_means, iauc_stds,
         'IAUC', 'Insertion AUC vs $\\lambda$  (↑ better)', 'higher'),
    ]:
        ax.errorbar(lambdas, means, yerr=stds,
                    marker='o', color='#2166ac', linewidth=2,
                    markersize=7, capsize=4,
                    label='Mean ± std')
        ax.axvline(x=0.5, color='#d6604d', linestyle='--',
                   linewidth=1.5, label='Default $\\lambda=0.5$')
        ax.set_xlabel('$\\lambda$ (harmonic mixing weight)', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(lambdas)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    plt.suptitle(
        f'H-GradCAM Lambda Sensitivity  '
        f'(GTZAN, n={n_valid}, DAUC range={dauc_range:.4f}, '
        f'IAUC range={iauc_range:.4f})',
        fontsize=10)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, 'fig_09_01_lambda_sweep.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Figure saved: {fig_path}")

    # ---- Save JSON ----
    out = {
        'lambda_values':  LAMBDA_VALUES,
        'n_valid':        n_valid,
        'n_skipped':      n_skipped,
        'dauc_range':     float(dauc_range),
        'iauc_range':     float(iauc_range),
        'conclusion':     conclusion,
        'results':        {str(l): agg[l] for l in LAMBDA_VALUES},
    }
    out_path = os.path.join(RESULTS_DIR, 'exp9_lambda_sweep.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    # ---- Upload ----
    print("\n[INFO] Copying to PROJECT_DIR...")
    copy_to_project(out_path,  'exp9_lambda_sweep.json')
    copy_to_project(fig_path,  'fig_09_01_lambda_sweep.png')

    print("\n" + "=" * 60)
    print("Program 10 completed successfully!")
    print("=" * 60)
    print(f"\n  DAUC range: {dauc_range:.4f}")
    print(f"  IAUC range: {iauc_range:.4f}")
    print(f"  Conclusion: {conclusion}")


if __name__ == "__main__":
    main()