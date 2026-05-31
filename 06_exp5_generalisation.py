"""
Program: 06_exp5_generalisation.py
Version: 1.0
Description:
    Experiment 5 — Generalisation Study.

    Evaluates whether H-GradCAM faithfulness generalises across two
    datasets with different tasks, genre taxonomies, and acoustic profiles:

    Dataset 1 — FMA-Small (8,000 tracks, 8 genres, MP3)
        Source: /content/drive/MyDrive/datasets/FMA-small.zip
        Metadata: /content/drive/MyDrive/datasets/fma_metadata.zip
        Task: 8-class genre classification
        Labels: genre_top column from tracks.csv

    Dataset 2 — Ballroom (698 tracks, 8 dance style classes, WAV)
        Source: /content/drive/MyDrive/datasets/Ballroom/data1.tar.gz
        Task: 8-class dance style classification
        Classes: ChaChaCha, Jive, Quickstep, Rumba (merged), Samba,
                 Tango, VienneseWaltz, Waltz
        Note: Rumba-American (7), Rumba-International (51), Rumba-Misc (40)
              merged into single Rumba class (98 files) due to small
              individual class sizes.

    For each dataset:
        1. Extract audio features (CQT, same parameters as GTZAN experiments)
        2. Train Short-chunk ResNet with label smoothing (same architecture,
           10-fold CV for FMA-Small, 5-fold CV for Ballroom due to size)
        3. Evaluate Grad-CAM + CQT (Variant B) vs H-GradCAM (Variant D)
           using DAUC/IAUC faithfulness protocol from Experiment 2

    All feature caches and models uploaded to Google Drive for reproducibility.

Input (Google Drive):
    - FMA-small.zip
    - fma_metadata.zip
    - Ballroom/data1.tar.gz

Output (Drive + local):
    - fma_cqt_cache.pkl              FMA-Small CQT features
    - ballroom_cqt_cache.pkl         Ballroom CQT features
    - model_fma_best.pth             Best FMA-Small fold model
    - model_ballroom_best.pth        Best Ballroom fold model
    - exp5_fma_results.json          DAUC/IAUC for FMA-Small
    - exp5_ballroom_results.json     DAUC/IAUC for Ballroom
    - exp5_generalisation_summary.json  Combined summary table
    - fig_05_01_generalisation_bar.png  Bar chart figure

GPU Required: Yes

Change Log:
    v1.0 - Initial implementation.
"""

# ============================================================================
# Dependencies
# ============================================================================
!pip install torch torchaudio librosa numpy scikit-learn matplotlib tqdm pandas -q

import sys
import os
import io
import json
import pickle
import tarfile
import zipfile
import shutil
from collections import defaultdict
from tqdm import tqdm
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import librosa
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import zoom, median_filter
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings("ignore")

# Fix PyTorch 2.6 weights_only warning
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

# ============================================================================
# Mount Google Drive
# ============================================================================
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

def safe_load(path):
    return torch.load(path, weights_only=False)

# ============================================================================
# Configuration
# ============================================================================
class Config:
    # Drive paths
    DRIVE_FMA_ZIP      = "/content/drive/MyDrive/datasets/FMA-small.zip"
    DRIVE_FMA_META_ZIP = "/content/drive/MyDrive/datasets/fma_metadata.zip"
    DRIVE_BALL_TAR     = "/content/drive/MyDrive/datasets/Ballroom/data1.tar.gz"

    # Local extraction dirs
    LOCAL_FMA_DIR      = "/content/fma_small"
    LOCAL_FMA_META_DIR = "/content/fma_metadata"
    LOCAL_BALL_DIR     = "/content/ballroom"

    # CQT parameters — identical to GTZAN experiments
    SAMPLE_RATE        = 22050
    HOP_LENGTH         = 512
    N_BINS             = 84
    BINS_PER_OCTAVE    = 12
    FMIN               = 32.7
    SEGMENT_DURATION   = 3.0

    # Model
    N_CLASSES_FMA      = 8
    N_CLASSES_BALL     = 8    # after Rumba merge
    IN_CHANNELS        = 1

    # Training
    BATCH_SIZE         = 32
    N_EPOCHS           = 50
    LR                 = 1e-4
    WEIGHT_DECAY       = 1e-5
    EARLY_STOP         = 15
    LABEL_SMOOTHING    = 0.1

    # CV folds
    N_FOLDS_FMA        = 5
    N_FOLDS_BALL       = 5    # Ballroom is small

    # Faithfulness
    N_PERTURBATION_STEPS = 50
    TEMPERATURE          = 3.0

    # HPSS
    HPSS_MEDIAN_FREQ   = 31
    HPSS_MEDIAN_TIME   = 31
    HPSS_BETA          = 2.0

    # Harmonic coherence
    N_HARMONICS        = 8
    SIGMA_HARMONIC     = 1.5
    AC_LAG_MIN         = 12
    AC_LAG_MAX         = 36

    # Drive output filenames
    DRIVE_FMA_CACHE      = "fma_cqt_cache.pkl"
    DRIVE_BALL_CACHE     = "ballroom_cqt_cache.pkl"
    DRIVE_FMA_MODEL      = "model_fma_best.pth"
    DRIVE_BALL_MODEL     = "model_ballroom_best.pth"
    DRIVE_FMA_RESULTS    = "exp5_fma_results.json"
    DRIVE_BALL_RESULTS   = "exp5_ballroom_results.json"
    DRIVE_SUMMARY        = "exp5_generalisation_summary.json"
    DRIVE_FIGURE         = "fig_05_01_generalisation_bar.png"

    RESULTS_DIR        = "/content/results_exp5"
    CKPT_DIR           = "/content/ckpts_exp5"

cfg = Config()
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
os.makedirs(cfg.CKPT_DIR,    exist_ok=True)

# Ballroom class mapping — merge three Rumba variants
BALLROOM_RAW_CLASSES = [
    'ChaChaCha', 'Jive', 'Quickstep',
    'Rumba-American', 'Rumba-International', 'Rumba-Misc',
    'Samba', 'Tango', 'VienneseWaltz', 'Waltz'
]
BALLROOM_MERGE = {
    'ChaChaCha':         'ChaChaCha',
    'Jive':              'Jive',
    'Quickstep':         'Quickstep',
    'Rumba-American':    'Rumba',
    'Rumba-International':'Rumba',
    'Rumba-Misc':        'Rumba',
    'Samba':             'Samba',
    'Tango':             'Tango',
    'VienneseWaltz':     'VienneseWaltz',
    'Waltz':             'Waltz',
}
BALLROOM_CLASSES = ['ChaChaCha', 'Jive', 'Quickstep', 'Rumba',
                    'Samba', 'Tango', 'VienneseWaltz', 'Waltz']

FMA_GENRES = ['Electronic', 'Experimental', 'Folk', 'Hip-Hop',
              'Instrumental', 'International', 'Pop', 'Rock']

# ============================================================================
# Model Definition (identical to all previous experiments)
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
    def __init__(self, n_classes=8, in_channels=1):
        super().__init__()
        self.conv1           = nn.Conv2d(in_channels, 64, 3, 1, 1)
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
# Dataset
# ============================================================================
class SegmentDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        cqt, label = self.data[idx]
        return torch.FloatTensor(cqt[None, :, :]), label

# ============================================================================
# CQT Feature Extraction
# ============================================================================
def audio_to_cqt_segments(audio, sr, segment_dur=3.0,
                           n_bins=84, bins_per_octave=12,
                           fmin=32.7, hop_length=512):
    """
    Convert raw audio array to list of normalised CQT segments.
    Each segment is (time_frames, n_bins) float32.
    """
    if sr != cfg.SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr,
                                 target_sr=cfg.SAMPLE_RATE)
        sr = cfg.SAMPLE_RATE

    seg_samples = int(segment_dur * sr)
    segments    = []

    for start in range(0, len(audio) - seg_samples + 1, seg_samples):
        chunk = audio[start:start + seg_samples]
        if np.abs(chunk).max() < 1e-6:
            continue
        try:
            cqt = np.abs(librosa.cqt(
                chunk, sr=sr, hop_length=hop_length,
                n_bins=n_bins, bins_per_octave=bins_per_octave,
                fmin=fmin))
            cqt = librosa.amplitude_to_db(cqt, ref=np.max)
            # Normalise to [0, 1]
            cqt = (cqt - cqt.min()) / (cqt.max() - cqt.min() + 1e-8)
            cqt = cqt.T.astype(np.float32)   # (time, freq)
            segments.append(cqt)
        except Exception:
            continue

    return segments

# ============================================================================
# FMA-Small Feature Extraction
# ============================================================================
def load_fma_labels():
    """
    Parse tracks.csv from FMA metadata.
    Returns dict: track_id (int) -> genre_top (str)
    Uses multi-level header: row 0 = category, row 1 = field name.
    """
    import pandas as pd
    tracks_csv = os.path.join(cfg.LOCAL_FMA_META_DIR, 'tracks.csv')
    tracks = pd.read_csv(tracks_csv, index_col=0, header=[0, 1])
    # genre_top is under ('track', 'genre_top')
    genre_series = tracks[('track', 'genre_top')].dropna()
    # Keep only FMA-Small tracks (subset == 'small')
    subset_series = tracks[('set', 'subset')]
    small_ids = subset_series[subset_series == 'small'].index
    genre_series = genre_series[genre_series.index.isin(small_ids)]
    return dict(genre_series)

def extract_fma(force=False):
    """
    Extract FMA-small.zip and fma_metadata.zip if not already done.
    Returns list of (cqt_segment, label_int) tuples.
    """
    # Check Drive cache first
    local_cache = os.path.join(cfg.RESULTS_DIR, 'fma_cqt_cache.pkl')
    drive_files = list_drive_files()
    
    if not force and cfg.DRIVE_FMA_CACHE in drive_files:
        print("[INFO] FMA CQT cache found on Drive.")
        if load_from_drive(cfg.DRIVE_FMA_CACHE, local_cache):
            with open(local_cache, 'rb') as f:
                return pickle.load(f)

    print("[INFO] Extracting FMA-small.zip...")
    if not os.path.exists(cfg.LOCAL_FMA_DIR):
        with zipfile.ZipFile(cfg.DRIVE_FMA_ZIP, 'r') as zf:
            zf.extractall('/content')
        print("[INFO] FMA-small extracted.")

    print("[INFO] Extracting fma_metadata.zip...")
    if not os.path.exists(cfg.LOCAL_FMA_META_DIR):
        with zipfile.ZipFile(cfg.DRIVE_FMA_META_ZIP, 'r') as zf:
            zf.extractall('/content')
        print("[INFO] FMA metadata extracted.")

    print("[INFO] Loading FMA genre labels...")
    id_to_genre = load_fma_labels()
    valid_genres = set(FMA_GENRES)
    genre_to_idx = {g: i for i, g in enumerate(FMA_GENRES)}

    print("[INFO] Computing CQT features for FMA-Small...")
    cache   = []
    skipped = 0

    # FMA audio is in fma_small/NNN/NNNNNN.mp3 structure
    fma_audio_dir = cfg.LOCAL_FMA_DIR
    # find the actual audio root
    for entry in os.listdir('/content'):
        if entry.startswith('fma_small'):
            fma_audio_dir = os.path.join('/content', entry)
            break

    mp3_files = []
    for root, dirs, files in os.walk(fma_audio_dir):
        for f in files:
            if f.endswith('.mp3'):
                mp3_files.append(os.path.join(root, f))

    print(f"[INFO] Found {len(mp3_files)} MP3 files in FMA-Small.")

    for mp3_path in tqdm(mp3_files, desc="FMA CQT extraction"):
        track_id = int(os.path.splitext(os.path.basename(mp3_path))[0])
        if track_id not in id_to_genre:
            skipped += 1
            continue
        genre = id_to_genre[track_id]
        if genre not in valid_genres:
            skipped += 1
            continue
        label = genre_to_idx[genre]

        try:
            audio, sr = librosa.load(mp3_path,
                                     sr=cfg.SAMPLE_RATE,
                                     mono=True, duration=30.0)
            segments = audio_to_cqt_segments(audio, sr)
            for seg in segments:
                cache.append((seg, label))
        except Exception:
            skipped += 1
            continue

    print(f"[INFO] FMA cache: {len(cache)} segments  "
          f"(skipped {skipped} tracks)")

    with open(local_cache, 'wb') as f:
        pickle.dump(cache, f)
    save_to_drive(local_cache, cfg.DRIVE_FMA_CACHE)
    print(f"[INFO] FMA cache uploaded to Drive: {cfg.DRIVE_FMA_CACHE}")
    return cache

def subsample_cache(cache, max_segs_per_track=3, seed=42):
    """
    Subsample cache to max_segs_per_track segments per track.
    Since segments from the same track are contiguous in the cache,
    we group by consecutive label runs and sample within each group.
    For a more principled approach we sample randomly per label group.
    """
    np.random.seed(seed)
    # Group indices by label, then subsample
    by_label = defaultdict(list)
    for idx, (_, lbl) in enumerate(cache):
        by_label[lbl].append(idx)

    # Within each label, split into track-sized chunks of ~9 segs
    # and sample max_segs_per_track from each chunk
    segs_per_track_approx = 9
    kept = []
    for lbl, indices in by_label.items():
        for chunk_start in range(0, len(indices),
                                 segs_per_track_approx):
            chunk = indices[chunk_start:
                            chunk_start + segs_per_track_approx]
            selected = np.random.choice(
                chunk,
                size=min(max_segs_per_track, len(chunk)),
                replace=False)
            kept.extend(selected)

    subsampled = [cache[i] for i in kept]
    np.random.shuffle(subsampled)
    print(f"[INFO] Subsampled cache: {len(cache)} → {len(subsampled)} "
          f"segments (max {max_segs_per_track} per track)")
    return subsampled
    
# ============================================================================
# Ballroom Feature Extraction
# ============================================================================
def extract_ballroom(force=False):
    """
    Extract Ballroom data1.tar.gz, merge Rumba variants, compute CQT.
    Returns list of (cqt_segment, label_int) tuples.
    """
    local_cache = os.path.join(cfg.RESULTS_DIR, 'ballroom_cqt_cache.pkl')
    drive_files = list_drive_files()
    
    if not force and cfg.DRIVE_BALL_CACHE in drive_files:
        print("[INFO] Ballroom CQT cache found on Drive.")
        if load_from_drive(cfg.DRIVE_BALL_CACHE, local_cache):
            with open(local_cache, 'rb') as f:
                return pickle.load(f)

    print("[INFO] Extracting Ballroom data1.tar.gz...")
    os.makedirs(cfg.LOCAL_BALL_DIR, exist_ok=True)
    with tarfile.open(cfg.DRIVE_BALL_TAR, 'r:gz') as tar:
        tar.extractall(cfg.LOCAL_BALL_DIR)
    print("[INFO] Ballroom extracted.")

    class_to_idx = {c: i for i, c in enumerate(BALLROOM_CLASSES)}
    cache        = []
    skipped      = 0

    ball_root = os.path.join(cfg.LOCAL_BALL_DIR, 'BallroomData')

    for raw_class in BALLROOM_RAW_CLASSES:
        class_dir    = os.path.join(ball_root, raw_class)
        merged_class = BALLROOM_MERGE[raw_class]
        label        = class_to_idx[merged_class]

        if not os.path.exists(class_dir):
            print(f"  [WARNING] {raw_class} directory not found, skipping.")
            continue

        wav_files = [f for f in os.listdir(class_dir)
                     if f.endswith('.wav')]

        for wav_file in tqdm(wav_files,
                             desc=f"Ballroom {raw_class}",
                             leave=False):
            wav_path = os.path.join(class_dir, wav_file)
            try:
                audio, sr = librosa.load(wav_path,
                                         sr=cfg.SAMPLE_RATE,
                                         mono=True)
                segments = audio_to_cqt_segments(audio, sr)
                for seg in segments:
                    cache.append((seg, label))
            except Exception:
                skipped += 1
                continue

    print(f"[INFO] Ballroom cache: {len(cache)} segments  "
          f"(skipped {skipped} files)")
    # Report class distribution
    counts = defaultdict(int)
    for _, lbl in cache:
        counts[BALLROOM_CLASSES[lbl]] += 1
    for cls, cnt in sorted(counts.items()):
        print(f"  {cls}: {cnt} segments")

    with open(local_cache, 'wb') as f:
        pickle.dump(cache, f)
    save_to_drive(local_cache, cfg.DRIVE_BALL_CACHE)
    print(f"[INFO] Ballroom cache uploaded: {cfg.DRIVE_BALL_CACHE}")
    return cache

# ============================================================================
# Training Utilities
# ============================================================================
def train_fold(train_data, val_data, n_classes, device, fold_tag, dataset_tag=''):
    """
    Train one fold. Returns (model, val_acc, val_f1).
    """
    model     = ShortChunkResNet(n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg.LABEL_SMOOTHING)
    optimizer = optim.Adam(model.parameters(),
                           lr=cfg.LR,
                           weight_decay=cfg.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)

    train_loader = DataLoader(
        SegmentDataset(train_data),
        batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True)
    val_loader = DataLoader(
        SegmentDataset(val_data),
        batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True)

    best_acc      = 0.0
    patience_ctr  = 0
    best_state    = None

    # Resume from epoch checkpoint if available
    epoch_ckpt_remote = f"exp5_{dataset_tag.lower()}_epoch_ckpt.pth"
    epoch_ckpt_local  = os.path.join(cfg.CKPT_DIR,
                                     f"exp5_{dataset_tag.lower()}_epoch_ckpt.pth")
    start_epoch = 0
    
    drive_files = list_drive_files()
    if epoch_ckpt_remote in drive_files:
        if load_from_drive(epoch_ckpt_remote, epoch_ckpt_local):
            eckpt = safe_load(epoch_ckpt_local)
            # Only resume if checkpoint is for the same fold
            if eckpt.get('fold_tag') == fold_tag:
                model.load_state_dict(eckpt['model_state_dict'])
                optimizer.load_state_dict(eckpt['optimizer_state_dict'])
                scheduler.load_state_dict(eckpt['scheduler_state_dict'])
                best_acc      = eckpt['best_acc']
                best_state    = eckpt['best_state']
                patience_ctr  = eckpt['patience_ctr']
                start_epoch   = eckpt['epoch'] + 1
                print(f"    [{fold_tag}] Resuming from epoch "
                      f"{start_epoch}/{cfg.N_EPOCHS}  "
                      f"best={best_acc:.2f}%")
            else:
                print(f"    [{fold_tag}] Epoch checkpoint is for "
                      f"different fold — starting fresh.")

    for epoch in range(start_epoch, cfg.N_EPOCHS):
        # Train
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        all_preds, all_tgts = [], []
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out   = model(x)
                val_loss += criterion(out, y).item()
                preds = out.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_tgts.extend(y.cpu().numpy())

        acc = 100.0 * accuracy_score(all_tgts, all_preds)
        scheduler.step(val_loss)
        
        if acc > best_acc:
            best_acc     = acc
            patience_ctr = 0
            best_state   = {k: v.clone() for k, v in
                            model.state_dict().items()}
        else:
            patience_ctr += 1

        # Progress every 2 epochs
        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f"({datetime.now().strftime('%H:%M:%S')}) - {fold_tag} epoch {epoch+1:3d}/{cfg.N_EPOCHS}  val_acc={acc:.2f}%  best={best_acc:.2f}%  patience={patience_ctr}/{cfg.EARLY_STOP}")

        # Save epoch checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            epoch_ckpt_data = {
                'fold_tag':            fold_tag,
                'epoch':               epoch,
                'model_state_dict':    model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc':            best_acc,
                'best_state':          best_state,
                'patience_ctr':        patience_ctr,
            }
            torch.save(epoch_ckpt_data, epoch_ckpt_local)
            save_to_drive(epoch_ckpt_local, epoch_ckpt_remote)
            print(f"    [{fold_tag}] Epoch {epoch+1} checkpoint "
                  f"saved to Drive.")

        if patience_ctr >= cfg.EARLY_STOP:
            print(f"    {fold_tag} early stop epoch {epoch+1}  "
                  f"best={best_acc:.2f}%")
            break

    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_tgts = [], []
    with torch.no_grad():
        for x, y in DataLoader(SegmentDataset(val_data),
                                batch_size=cfg.BATCH_SIZE):
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_tgts.extend(y.numpy())

    val_acc = 100.0 * accuracy_score(all_tgts, all_preds)
    val_f1  = f1_score(all_tgts, all_preds, average='macro',
                       zero_division=0)
    return model, val_acc, val_f1

def cross_validate(cache, n_classes, n_folds, dataset_tag, device):
    """
    K-fold CV. Returns (best_model, mean_acc, std_acc, mean_f1).
    """
    # Stratified split by label
    by_label = defaultdict(list)
    for idx, (_, lbl) in enumerate(cache):
        by_label[lbl].append(idx)

    fold_assignments = defaultdict(list)
    for lbl, indices in by_label.items():
        np.random.shuffle(indices)
        for i, idx in enumerate(indices):
            fold_assignments[i % n_folds].append(idx)
    accs, f1s     = [], []
    best_acc_cv   = 0.0
    best_model_cv = None
    start_fold    = 0

    # Resume from Drive checkpoint if available
    ckpt_remote = f"exp5_{dataset_tag.lower()}_cv_checkpoint.pth"
    ckpt_local  = os.path.join(cfg.CKPT_DIR,
                               f"exp5_{dataset_tag.lower()}_cv.pth")
    drive_files = list_drive_files()
    
    if ckpt_remote in drive_files:
        if load_from_drive(ckpt_remote, ckpt_local):
            ckpt       = safe_load(ckpt_local)
            accs       = ckpt['accs']
            f1s        = ckpt['f1s']
            start_fold = ckpt['fold'] + 1
            best_acc_cv = ckpt['best_acc_cv']
            best_model_cv = ShortChunkResNet(
                n_classes=n_classes).to(
                next(iter([torch.device('cuda')
                           if torch.cuda.is_available()
                           else torch.device('cpu')])))
            best_model_cv.load_state_dict(ckpt['best_model_state'])
            best_model_cv.eval()
            print(f"[INFO] [{dataset_tag}] Resuming from fold "
                  f"{start_fold + 1}/{n_folds}  "
                  f"(completed: {accs})")
    else:
        print(f"[INFO] [{dataset_tag}] Starting fresh CV.")

    for fold in range(start_fold, n_folds):
        val_idx   = fold_assignments[fold]
        train_idx = [i for f in range(n_folds)
                     if f != fold
                     for i in fold_assignments[f]]
        train_data = [cache[i] for i in train_idx]
        val_data   = [cache[i] for i in val_idx]

        print(f"  [{dataset_tag}] Fold {fold+1}/{n_folds}  "
              f"train={len(train_data)}  val={len(val_data)}")

        model, acc, f1 = train_fold(train_data, val_data, n_classes, device, f"{dataset_tag} fold{fold+1}", dataset_tag=dataset_tag)
        accs.append(acc)
        f1s.append(f1)
        print(f"    acc={acc:.2f}%  macro_f1={f1:.4f}")

        if acc > best_acc_cv:
            best_acc_cv   = acc
            best_model_cv = model

        # Fold-level checkpoint — saved after every fold
        fold_ckpt_remote = f"exp5_{dataset_tag.lower()}_fold_ckpt.pth"
        fold_ckpt_local  = os.path.join(
            cfg.CKPT_DIR,
            f"exp5_{dataset_tag.lower()}_fold_ckpt.pth")
        fold_ckpt_data = {
            'fold':             fold,
            'accs':             accs,
            'f1s':              f1s,
            'best_acc_cv':      best_acc_cv,
            'best_model_state': best_model_cv.state_dict(),
        }
        torch.save(fold_ckpt_data, fold_ckpt_local)
        save_to_drive(fold_ckpt_local, fold_ckpt_remote)
        print(f"({datetime.now().strftime('%H:%M:%S')}) - "
              f"[{dataset_tag}] Fold {fold+1} checkpoint saved to Drive.")

        # Delete epoch checkpoint for this fold — no longer needed
        epoch_ckpt_remote = f"exp5_{dataset_tag.lower()}_epoch_ckpt.pth"
        # Note: Drive doesn't have a simple delete in this helper,
        # but we can ignore as Drive has plenty of space

        # Save fold checkpoint to Drive after every fold
        ckpt_data = {
            'fold':             fold,
            'accs':             accs,
            'f1s':              f1s,
            'best_acc_cv':      best_acc_cv,
            'best_model_state': best_model_cv.state_dict(),
        }
        torch.save(ckpt_data, ckpt_local)
        save_to_drive(ckpt_local, ckpt_remote)
        print(f"    [{dataset_tag}] Fold {fold+1} checkpoint "
              f"saved to Drive.")

    mean_acc = float(np.mean(accs))
    std_acc  = float(np.std(accs))
    mean_f1  = float(np.mean(f1s))
    std_f1   = float(np.std(f1s))

    print(f"\n  [{dataset_tag}] CV: "
          f"acc={mean_acc:.2f}±{std_acc:.2f}  "
          f"macro_f1={mean_f1:.4f}±{std_f1:.4f}")

    return best_model_cv, mean_acc, std_acc, mean_f1, std_f1

# ============================================================================
# Saliency — Grad-CAM and H-GradCAM (identical to Experiment 2 v1.5)
# ============================================================================
def _normalise(cam):
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(cam)

def _resize_to(sal, target):
    if sal.shape == target:
        return sal
    return zoom(sal, (target[0]/sal.shape[0], target[1]/sal.shape[1]),
                order=1)

def hpss_separation(cqt):
    H   = median_filter(cqt, size=(1, cfg.HPSS_MEDIAN_FREQ), mode='reflect')
    P   = median_filter(cqt, size=(cfg.HPSS_MEDIAN_TIME, 1), mode='reflect')
    M_H = H**cfg.HPSS_BETA / (H**cfg.HPSS_BETA + P**cfg.HPSS_BETA + 1e-8)
    return M_H, 1.0 - M_H

def compute_harmonic_coherence(cqt):
    T, K = cqt.shape
    C    = np.zeros((T, K), dtype=np.float32)
    log  = np.log1p(cqt)
    for t in range(T):
        fr  = log[t]; fm = fr.max() + 1e-8
        ac  = np.correlate(fr, fr, mode='full')[len(fr)-1:]
        lag = int(np.argmax(
            ac[cfg.AC_LAG_MIN:cfg.AC_LAG_MAX])) + cfg.AC_LAG_MIN
        for k in range(K):
            s = 0.0
            for n in range(1, cfg.N_HARMONICS + 1):
                p = k + n * lag
                if p >= K: break
                s += fr[p] / fm
            C[t, k] = np.tanh(s)
    return C

def gradcam_saliency(model, cqt, label, device):
    """Standard Grad-CAM upsampled to CQT resolution."""
    model.zero_grad()
    x   = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    x.requires_grad_(True)
    out = model(x)
    out[0, label].backward()
    grads   = model.gradients[0]
    acts    = model.activations[0]
    weights = grads.mean(dim=(1, 2))
    cam     = F.relu((weights[:, None, None] * acts).sum(0))
    cam     = cam.cpu().detach().numpy()
    return _normalise(_resize_to(cam, cqt.shape))

def hgradcam_saliency(model, cqt, label, device):
    """H-GradCAM Option A — input-space HPSS masking."""
    M_H, M_P = hpss_separation(cqt)
    base     = gradcam_saliency(model, cqt, label, device)
    cam_h    = _normalise(base * M_H)
    cam_p    = _normalise(base * M_P)
    return _normalise(0.5 * cam_h + 0.5 * cam_p)

# ============================================================================
# Confidence + Perturbation (identical to Experiment 2 v1.5)
# ============================================================================
def confidence(model, cqt, device, T=None):
    T = T or cfg.TEMPERATURE
    x = torch.FloatTensor(cqt[None, None, :, :]).to(device)
    with torch.no_grad():
        logits = model(x) / T
        probs  = F.softmax(logits, dim=1)
        c, p   = probs.max(dim=1)
    return c.item(), p.item()

def dauc_iauc(model, cqt, sal, label, baseline, device):
    if sal.shape != cqt.shape:
        sal = _resize_to(sal, cqt.shape)
    freq_order = np.argsort(sal.mean(axis=0))[::-1].copy()
    x_ax       = np.linspace(0, 1, cfg.N_PERTURBATION_STEPS + 1)
    n_bins     = len(freq_order)

    orig_c, _  = confidence(model, cqt,      device)
    base_c, _  = confidence(model, baseline, device)

    del_c = [orig_c]
    ins_c = [base_c]

    for step in range(cfg.N_PERTURBATION_STEPS):
        n_act = min(max(1, int((step+1)/cfg.N_PERTURBATION_STEPS * n_bins)),
                    n_bins)
        # deletion
        d = cqt.copy()
        for i in range(n_act):
            d[:, freq_order[i]] = baseline[:, freq_order[i]]
        c, _ = confidence(model, d, device)
        del_c.append(c)
        # insertion
        ins = baseline.copy()
        for i in range(n_act):
            ins[:, freq_order[i]] = cqt[:, freq_order[i]]
        c, _ = confidence(model, ins, device)
        ins_c.append(c)

    return (float(np.trapz(del_c, x_ax)),
            float(np.trapz(ins_c, x_ax)))

# ============================================================================
# Faithfulness Evaluation
# ============================================================================
def evaluate_faithfulness(model, cache, dataset_tag, device):
    """
    Evaluate Grad-CAM (Variant B) and H-GradCAM (Variant D) on a cache.
    Returns dict with DAUC/IAUC per variant.
    """
    # Stratified test split (20% of data)
    by_label = defaultdict(list)
    for idx, (_, lbl) in enumerate(cache):
        by_label[lbl].append(idx)

    test_idx = []
    for lbl, indices in by_label.items():
        n_test = max(1, len(indices) // 5)
        test_idx.extend(indices[:n_test])
    test_data = [cache[i] for i in sorted(test_idx)]
    print(f"  [{dataset_tag}] Test set: {len(test_data)} segments")

    # Mean baseline
    mean_cqt = np.mean(np.stack([c for c, _ in test_data]), axis=0)
    base_c, base_p = confidence(model, mean_cqt, device)
    print(f"  [{dataset_tag}] Mean-baseline conf={base_c:.4f}")

    results = {'gradcam': {'dauc': [], 'iauc': []},
               'hgradcam': {'dauc': [], 'iauc': []}}
    n_valid = 0

    for cqt, label in tqdm(test_data,
                           desc=f"{dataset_tag} faithfulness"):
        _, pred = confidence(model, cqt, device)
        if pred != label:
            continue
        n_valid += 1

        sal_b = gradcam_saliency(model, cqt, label, device)
        sal_d = hgradcam_saliency(model, cqt, label, device)

        da_b, ia_b = dauc_iauc(model, cqt, sal_b, label, mean_cqt, device)
        da_d, ia_d = dauc_iauc(model, cqt, sal_d, label, mean_cqt, device)

        results['gradcam']['dauc'].append(da_b)
        results['gradcam']['iauc'].append(ia_b)
        results['hgradcam']['dauc'].append(da_d)
        results['hgradcam']['iauc'].append(ia_d)

    print(f"  [{dataset_tag}] Valid: {n_valid}")

    out = {}
    for method in ['gradcam', 'hgradcam']:
        da = np.array(results[method]['dauc'])
        ia = np.array(results[method]['iauc'])
        out[method] = {
            'dauc_mean': float(da.mean()),
            'dauc_std':  float(da.std()),
            'iauc_mean': float(ia.mean()),
            'iauc_std':  float(ia.std()),
            'n_valid':   n_valid,
        }
    return out

# ============================================================================
# Bar Chart
# ============================================================================
def plot_generalisation_bar(gtzan, fma, ballroom, fig_path):
    """
    Grouped bar chart: DAUC and IAUC for Grad-CAM vs H-GradCAM
    across three datasets.
    """
    datasets  = ['GTZAN', 'FMA-Small', 'Ballroom']
    gradcam_dauc  = [gtzan['gradcam']['dauc_mean'],
                     fma['gradcam']['dauc_mean'],
                     ballroom['gradcam']['dauc_mean']]
    hgradcam_dauc = [gtzan['hgradcam']['dauc_mean'],
                     fma['hgradcam']['dauc_mean'],
                     ballroom['hgradcam']['dauc_mean']]
    gradcam_iauc  = [gtzan['gradcam']['iauc_mean'],
                     fma['gradcam']['iauc_mean'],
                     ballroom['gradcam']['iauc_mean']]
    hgradcam_iauc = [gtzan['hgradcam']['iauc_mean'],
                     fma['hgradcam']['iauc_mean'],
                     ballroom['hgradcam']['iauc_mean']]

    x     = np.arange(len(datasets))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # DAUC
    axes[0].bar(x - width/2, gradcam_dauc,  width,
                label='Grad-CAM', color='#2166ac', alpha=0.85)
    axes[0].bar(x + width/2, hgradcam_dauc, width,
                label='H-GradCAM (Ours)', color='#d6604d', alpha=0.85)
    axes[0].set_title('Deletion AUC (↓ better)', fontsize=12)
    axes[0].set_xticks(x); axes[0].set_xticklabels(datasets, fontsize=11)
    axes[0].set_ylabel('DAUC', fontsize=11)
    axes[0].legend(fontsize=10); axes[0].grid(axis='y', alpha=0.3)

    # IAUC
    axes[1].bar(x - width/2, gradcam_iauc,  width,
                label='Grad-CAM', color='#2166ac', alpha=0.85)
    axes[1].bar(x + width/2, hgradcam_iauc, width,
                label='H-GradCAM (Ours)', color='#d6604d', alpha=0.85)
    axes[1].set_title('Insertion AUC (↑ better)', fontsize=12)
    axes[1].set_xticks(x); axes[1].set_xticklabels(datasets, fontsize=11)
    axes[1].set_ylabel('IAUC', fontsize=11)
    axes[1].legend(fontsize=10); axes[1].grid(axis='y', alpha=0.3)

    plt.suptitle('H-GradCAM Generalisation Study', fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Generalisation bar chart saved: {fig_path}")

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "="*60)
    print("Experiment 5: Generalisation Study")
    print("Datasets: FMA-Small + Ballroom")
    print("="*60)

    device = torch.device('cuda')
    np.random.seed(42)
    torch.manual_seed(42)

    # ----------------------------------------------------------------
    # Load GTZAN reference results from Experiment 2
    # (Grad-CAM + CQT Variant B and H-GradCAM Variant D)
    # ----------------------------------------------------------------
    print("\n[INFO] Loading GTZAN reference results from Drive...")
    gtzan_local = os.path.join(cfg.RESULTS_DIR, 'gtzan_ref.json')
    drive_files = list_drive_files()
    
    if 'exp2_faithfulness_results.json' in drive_files:
        if load_from_drive('exp2_faithfulness_results.json', gtzan_local):
            with open(gtzan_local) as f:
                exp2 = json.load(f)
            # exp2 has keys: gradcam, gradcam_plusplus, hgradcam
            gtzan_ref = {
                'gradcam': {
                    'dauc_mean': exp2['results']['gradcam']['dauc_mean'],
                    'dauc_std':  exp2['results']['gradcam']['dauc_std'],
                    'iauc_mean': exp2['results']['gradcam']['iauc_mean'],
                    'iauc_std':  exp2['results']['gradcam']['iauc_std'],
                    'n_valid':   exp2['results']['gradcam']['n_samples'],
                },
                'hgradcam': {
                    'dauc_mean': exp2['results']['hgradcam']['dauc_mean'],
                    'dauc_std':  exp2['results']['hgradcam']['dauc_std'],
                    'iauc_mean': exp2['results']['hgradcam']['iauc_mean'],
                    'iauc_std':  exp2['results']['hgradcam']['iauc_std'],
                    'n_valid':   exp2['results']['hgradcam']['n_samples'],
                }
            }
            print("[INFO] GTZAN reference loaded.")
        else:
            print("[WARNING] Could not load GTZAN reference. "
                  "Using hardcoded values from Experiment 2.")
            gtzan_ref = {
                'gradcam':  {'dauc_mean': 0.2237, 'dauc_std': 0.0165,
                             'iauc_mean': 0.2827, 'iauc_std': 0.0244,
                             'n_valid': 985},
                'hgradcam': {'dauc_mean': 0.2240, 'dauc_std': 0.0166,
                             'iauc_mean': 0.2803, 'iauc_std': 0.0253,
                             'n_valid': 985},
            }
    else:
        print("[WARNING] GTZAN reference not found on Drive. "
              "Using hardcoded values from Experiment 2.")
        gtzan_ref = {
            'gradcam':  {'dauc_mean': 0.2237, 'dauc_std': 0.0165,
                         'iauc_mean': 0.2827, 'iauc_std': 0.0244,
                         'n_valid': 985},
            'hgradcam': {'dauc_mean': 0.2240, 'dauc_std': 0.0166,
                         'iauc_mean': 0.2803, 'iauc_std': 0.0253,
                         'n_valid': 985},
        }

    # ----------------------------------------------------------------
    # FMA-Small
    # ----------------------------------------------------------------
    print("\n" + "="*60)
    print("FMA-Small")
    print("="*60)

    fma_cache = extract_fma()
    fma_cache = subsample_cache(fma_cache, max_segs_per_track=3)
    print(f"[INFO] FMA cache: {len(fma_cache)} segments  "
          f"classes={cfg.N_CLASSES_FMA}")

    # Check Drive for existing model
    fma_model_local = os.path.join(cfg.CKPT_DIR, 'model_fma.pth')
    if cfg.DRIVE_FMA_MODEL in drive_files:
        if load_from_drive(cfg.DRIVE_FMA_MODEL, fma_model_local):
            print("[INFO] FMA model loaded from Drive (skipping training).")
            fma_model = ShortChunkResNet(
                n_classes=cfg.N_CLASSES_FMA).to(device)
            ckpt = safe_load(fma_model_local)
            state = ckpt.get('model_state_dict', ckpt) \
                if isinstance(ckpt, dict) else ckpt
            fma_model.load_state_dict(state)
            fma_model.eval()
            fma_acc = fma_f1 = None
        else:
            print("[INFO] Training FMA-Small backbone...")
            fma_model, fma_acc, fma_std, fma_f1, fma_f1_std = \
                cross_validate(fma_cache, cfg.N_CLASSES_FMA,
                               cfg.N_FOLDS_FMA, 'FMA', device)
            torch.save({'model_state_dict': fma_model.state_dict(),
                        'acc': fma_acc, 'f1': fma_f1},
                       fma_model_local)
            save_to_drive(fma_model_local, cfg.DRIVE_FMA_MODEL)
            print(f"[INFO] FMA model saved. acc={fma_acc:.2f}% f1={fma_f1:.4f}")
    else:
        print("[INFO] Training FMA-Small backbone...")
        fma_model, fma_acc, fma_std, fma_f1, fma_f1_std = \
            cross_validate(fma_cache, cfg.N_CLASSES_FMA,
                           cfg.N_FOLDS_FMA, 'FMA', device)
        torch.save({'model_state_dict': fma_model.state_dict(),
                    'acc': fma_acc, 'f1': fma_f1},
                   fma_model_local)
        save_to_drive(fma_model_local, cfg.DRIVE_FMA_MODEL)
        print(f"[INFO] FMA model saved. acc={fma_acc:.2f}% f1={fma_f1:.4f}")

    # Skip FMA faithfulness evaluation if already computed and on Drive
    fma_results_local = os.path.join(cfg.RESULTS_DIR,
                                     'exp5_fma_results.json')
    if cfg.DRIVE_FMA_RESULTS in drive_files:
        if load_from_drive(cfg.DRIVE_FMA_RESULTS, fma_results_local):
            print("[INFO] FMA faithfulness results loaded from Drive — skipping.")
            with open(fma_results_local) as f:
                fma_results = json.load(f)
        else:
            print("\n[INFO] Evaluating H-GradCAM faithfulness on FMA-Small...")
            fma_results = evaluate_faithfulness(
                fma_model, fma_cache, 'FMA', device)
            with open(fma_results_local, 'w') as f:
                json.dump(fma_results, f, indent=2)
            save_to_drive(fma_results_local, cfg.DRIVE_FMA_RESULTS)
    else:
        print("\n[INFO] Evaluating H-GradCAM faithfulness on FMA-Small...")
        fma_results = evaluate_faithfulness(
            fma_model, fma_cache, 'FMA', device)
        with open(fma_results_local, 'w') as f:
            json.dump(fma_results, f, indent=2)
        save_to_drive(fma_results_local, cfg.DRIVE_FMA_RESULTS)

    print("\nFMA-Small results:")
    for method in ['gradcam', 'hgradcam']:
        r = fma_results[method]
        print(f"  {method}: DAUC={r['dauc_mean']:.4f}±{r['dauc_std']:.4f}  "
              f"IAUC={r['iauc_mean']:.4f}±{r['iauc_std']:.4f}")
    
    # ----------------------------------------------------------------
    # Ballroom
    # ----------------------------------------------------------------
    print("\n" + "="*60)
    print("Ballroom")
    print("="*60)

    ball_cache = extract_ballroom()
    print(f"[INFO] Ballroom cache: {len(ball_cache)} segments  "
          f"classes={cfg.N_CLASSES_BALL}")

    # Update drive_files after extraction
    drive_files = list_drive_files()
    
    ball_model_local = os.path.join(cfg.CKPT_DIR, 'model_ballroom.pth')
    if cfg.DRIVE_BALL_MODEL in drive_files:
        if load_from_drive(cfg.DRIVE_BALL_MODEL, ball_model_local):
            print("[INFO] Ballroom model loaded from Drive (skipping training).")
            ball_model = ShortChunkResNet(
                n_classes=cfg.N_CLASSES_BALL).to(device)
            ckpt = safe_load(ball_model_local)
            state = ckpt.get('model_state_dict', ckpt) \
                if isinstance(ckpt, dict) else ckpt
            ball_model.load_state_dict(state)
            ball_model.eval()
            ball_acc = ball_f1 = None
        else:
            print("[INFO] Training Ballroom backbone...")
            ball_model, ball_acc, ball_std, ball_f1, ball_f1_std = \
                cross_validate(ball_cache, cfg.N_CLASSES_BALL,
                               cfg.N_FOLDS_BALL, 'Ballroom', device)
            torch.save({'model_state_dict': ball_model.state_dict(),
                        'acc': ball_acc, 'f1': ball_f1},
                       ball_model_local)
            save_to_drive(ball_model_local, cfg.DRIVE_BALL_MODEL)
            print(f"[INFO] Ballroom model saved. acc={ball_acc:.2f}% f1={ball_f1:.4f}")
    else:
        print("[INFO] Training Ballroom backbone...")
        ball_model, ball_acc, ball_std, ball_f1, ball_f1_std = \
            cross_validate(ball_cache, cfg.N_CLASSES_BALL,
                           cfg.N_FOLDS_BALL, 'Ballroom', device)
        torch.save({'model_state_dict': ball_model.state_dict(),
                    'acc': ball_acc, 'f1': ball_f1},
                   ball_model_local)
        save_to_drive(ball_model_local, cfg.DRIVE_BALL_MODEL)
        print(f"[INFO] Ballroom model saved. acc={ball_acc:.2f}% f1={ball_f1:.4f}")

    print("\n[INFO] Evaluating H-GradCAM faithfulness on Ballroom...")
    ball_results = evaluate_faithfulness(
        ball_model, ball_cache, 'Ballroom', device)

    ball_results_local = os.path.join(cfg.RESULTS_DIR, 'exp5_ballroom_results.json')
    with open(ball_results_local, 'w') as f:
        json.dump(ball_results, f, indent=2)
    save_to_drive(ball_results_local, cfg.DRIVE_BALL_RESULTS)

    print("\nBallroom results:")
    for method in ['gradcam', 'hgradcam']:
        r = ball_results[method]
        print(f"  {method}: DAUC={r['dauc_mean']:.4f}±{r['dauc_std']:.4f}  "
              f"IAUC={r['iauc_mean']:.4f}±{r['iauc_std']:.4f}")

    # ----------------------------------------------------------------
    # Summary table
    # ----------------------------------------------------------------
    print("\n" + "="*60)
    print("Generalisation Summary")
    print("="*60)

    summary = {
        'GTZAN':      gtzan_ref,
        'FMA-Small':  fma_results,
        'Ballroom':   ball_results,
    }

    print(f"\n{'Dataset':<14} {'Method':<12} "
          f"{'DAUC↓':>10} {'IAUC↑':>10}")
    print("-" * 50)
    for ds, res in summary.items():
        for method in ['gradcam', 'hgradcam']:
            r = res[method]
            label = 'Grad-CAM' if method == 'gradcam' else 'H-GradCAM'
            print(f"  {ds:<12} {label:<12} "
                  f"{r['dauc_mean']:>8.4f}  {r['iauc_mean']:>8.4f}")
        print()

    summary_path = os.path.join(cfg.RESULTS_DIR,
                                'exp5_generalisation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    save_to_drive(summary_path, cfg.DRIVE_SUMMARY)

    # ----------------------------------------------------------------
    # Figure
    # ----------------------------------------------------------------
    fig_path = os.path.join(cfg.RESULTS_DIR,
                            'fig_05_01_generalisation_bar.png')
    plot_generalisation_bar(gtzan_ref, fma_results, ball_results,
                            fig_path)
    save_to_drive(fig_path, cfg.DRIVE_FIGURE)

    # --- Sync to ensure all writes are flushed ---
    print("\n[SYNC] Flushing file system buffers...")
    os.sync()
    print("[SYNC] Complete.")

    print("\n" + "="*60)
    print("Experiment 5 completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()