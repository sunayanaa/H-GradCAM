"""
Program: 02_mel_baseline.py
Version: 1.2
Description: 
    Trains a Short-chunk ResNet on GTZAN dataset using Mel spectrogram input.
    This implements:
    - Experiment 1 baseline comparison (Mel vs CQT)
    - Experiment 4 Ablation Variant A (Vanilla Grad-CAM baseline)
    Input: GTZAN.zip from Google Drive or uses existing extracted files
    Output: Trained model checkpoint, model_01_baseline_mel.pth, classification metrics, figures saved to Google Drive.
    Figures:   fig_02_01_confusion_matrix.png, fig_02_02_per_genre_f1.png, fig_02_03_training_curve.png

    GPU Required: Yes
    Dependencies: torch, torchaudio, librosa, numpy, scikit-learn, matplotlib, seaborn, tqdm, pandas

Change Log:
    v1.2 - Removed hardcoded stale CQT accuracy (96.86%) from final print block.
            Updated print to show correct label-smoothed CQT reference numbers
            (97.36 ± 0.68). Cosmetic only — no logic changed.
    v1.1 - Added upload of consolidated best-fold model as model_01_baseline_mel.pth
            to Drive (canonical filename expected by 05_exp4_ablation.py as
            Ablation Variant A input). Without this, Experiment 4 cannot locate
            the Mel model. gtzan_mel_cache.pkl upload confirmed present (line 148).
    v1.0 - Initial implementation: Mel spectrogram processing, 10-fold CV with checkpointing
"""

# Install dependencies
!pip install torch torchaudio librosa numpy scikit-learn matplotlib seaborn tqdm pandas -q


import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import os
import zipfile
import json
import pickle
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import shutil
import warnings
warnings.filterwarnings("ignore")

# --- Fix PyTorch 2.6 weights_only warning ---
import torch.serialization
import numpy as np
try:
    torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])
except AttributeError:
    try:
        torch.serialization.add_safe_globals([np._core.multiarray._reconstruct])
    except:
        pass  # If neither works, we'll use weights_only=False in load

# --- GPU Check ---
if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU")
    print("Please switch your Colab runtime to a T4 GPU and restart.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")

# --- Mount Google Drive ---
from google.colab import drive
drive.mount('/content/drive')

# --- Google Drive Configuration ---
PROJECT_DIR = "/content/drive/MyDrive/paper/harmonic-GradCAM/"  # Persistent storage

# --- Google Drive Helper Functions ---
def ensure_project_dir():
    """Create project directory in Google Drive if it doesn't exist."""
    os.makedirs(PROJECT_DIR, exist_ok=True)

def save_to_drive(local_filepath, remote_filename):
    """Copy a local file to Google Drive project folder."""
    ensure_project_dir()
    dest_path = os.path.join(PROJECT_DIR, remote_filename)
    try:
        shutil.copy2(local_filepath, dest_path)
        print(f"  [DRIVE OK] {local_filepath}  →  {dest_path}")
    except Exception as e:
        print(f"  [DRIVE FAIL] {local_filepath}: {e}")

def load_from_drive(remote_filename, local_filepath):
    """Copy a file from Google Drive project folder to local path."""
    ensure_project_dir()
    src_path = os.path.join(PROJECT_DIR, remote_filename)
    if os.path.exists(src_path):
        try:
            shutil.copy2(src_path, local_filepath)
            print(f"  [DRIVE OK] {src_path}  →  {local_filepath}")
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
    """Safely load torch checkpoint handling PyTorch 2.6+ weights_only issue."""
    try:
        return torch.load(filepath, weights_only=False)
    except Exception as e:
        print(f"[WARNING] Loading with weights_only=False: {e}")
        return torch.load(filepath, weights_only=False)

# --- Configuration ---
class Config:
    # Paths
    DRIVE_DIR = "/content/drive/MyDrive/datasets"
    GTZAN_ZIP = f"{DRIVE_DIR}/GTZAN.zip"
    LOCAL_EXTRACT_DIR = "/content/gtzan_extracted"
    
    # Audio parameters (Mel spectrogram)
    SAMPLE_RATE = 22050
    HOP_LENGTH = 512
    N_FFT = 2048
    N_MELS = 128
    FMAX = 8000
    
    # Segment parameters (3-second chunks)
    SEGMENT_DURATION = 3.0
    SEGMENT_SAMPLES = int(SEGMENT_DURATION * SAMPLE_RATE)
    
    # Model parameters
    N_CLASSES = 10
    IN_CHANNELS = 1
    
    # Training
    BATCH_SIZE = 32
    N_EPOCHS = 50
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    N_FOLDS = 10
    EARLY_STOPPING_PATIENCE = 15
    
    # Directories
    CHECKPOINT_DIR = "/content/checkpoints_mel"
    RESULTS_DIR = "/content/results_mel"
    
    # Drive filenames (distinct from CQT experiment)
    DRIVE_MODEL_PATH = "model_02_mel_baseline.pth"
    DRIVE_METRICS_PATH = "metrics_02_mel_baseline.json"
    DRIVE_CONFUSION_MATRIX = "fig_02_01_confusion_matrix.png"
    DRIVE_PER_GENRE_F1 = "fig_02_02_per_genre_f1.png"
    DRIVE_TRAINING_CURVE = "fig_02_03_training_curve.png"
    DRIVE_MEL_CACHE = "gtzan_mel_cache.pkl"

    # Canonical filename consumed by 05_exp4_ablation.py as Ablation Variant A.
    # Must match DRIVE_MEL_MODEL in 05_exp4_ablation.py Config exactly.
    DRIVE_ABLATION_MODEL_PATH = "model_01_baseline_mel.pth"

    # Main checkpoint for resume
    DRIVE_MAIN_CHECKPOINT = "main_checkpoint_02.pth"
    
cfg = Config()

# --- Create directories ---
os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

# --- Genre mapping ---
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# ============================================================================
# Data Processing Functions
# ============================================================================

def extract_gtzan():
    """Extract GTZAN dataset from zip file to local storage."""
    print("\n[INFO] Extracting GTZAN dataset...")

    # Check if already extracted with files
    has_files = False
    for genre in GENRES:
        genre_path = os.path.join(cfg.LOCAL_EXTRACT_DIR, genre)
        if os.path.exists(genre_path) and len(os.listdir(genre_path)) > 0:
            has_files = True
            break
    
    if has_files:
        print("[INFO] GTZAN already extracted, skipping.")
        return
    
    # Clean and re-extract
    if os.path.exists(cfg.LOCAL_EXTRACT_DIR):
        shutil.rmtree(cfg.LOCAL_EXTRACT_DIR)
    os.makedirs(cfg.LOCAL_EXTRACT_DIR, exist_ok=True)
    
    with zipfile.ZipFile(cfg.GTZAN_ZIP, 'r') as zf:
        zf.extractall(cfg.LOCAL_EXTRACT_DIR)
    
    # Find and organize wav files by genre
    wav_files = []
    for root, dirs, files in os.walk(cfg.LOCAL_EXTRACT_DIR):
        for file in files:
            if file.endswith('.wav'):
                wav_files.append(os.path.join(root, file))
    
    print(f"[INFO] Found {len(wav_files)} .wav files")
    
    # Organize by genre
    for wav_path in wav_files:
        filename = os.path.basename(wav_path).lower()
        genre = None
        for g in GENRES:
            if filename.startswith(g):
                genre = g
                break
        
        if genre:
            genre_dir = os.path.join(cfg.LOCAL_EXTRACT_DIR, genre)
            os.makedirs(genre_dir, exist_ok=True)
            target_path = os.path.join(genre_dir, os.path.basename(wav_path))
            if not os.path.exists(target_path):
                shutil.move(wav_path, target_path)
    
    # Verify
    for genre in GENRES:
        genre_dir = os.path.join(cfg.LOCAL_EXTRACT_DIR, genre)
        if os.path.exists(genre_dir):
            n_files = len([f for f in os.listdir(genre_dir) if f.endswith('.wav')])
            print(f"[INFO] {genre}: {n_files} files")

def compute_mel_spectrogram(audio, sr):
    """Compute Mel spectrogram of audio."""
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        n_mels=cfg.N_MELS,
        fmax=cfg.FMAX
    )
    # Convert to dB scale (log)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    # Normalize to [0, 1]
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    return mel_spec_norm

def segment_audio(audio, sr):
    """Segment audio into fixed-duration chunks."""
    n_segments = len(audio) // cfg.SEGMENT_SAMPLES
    segments = []
    for i in range(n_segments):
        start = i * cfg.SEGMENT_SAMPLES
        end = start + cfg.SEGMENT_SAMPLES
        segments.append(audio[start:end])
    return segments

def load_gtzan_data():
    """Load all GTZAN audio files, compute Mel spectrograms, and create segments.
       Uses Drive caching to persist across Colab sessions."""
    print("\n[INFO] Loading GTZAN data (Mel spectrograms)...")
    
    local_cache = os.path.join(cfg.CHECKPOINT_DIR, "mel_data.pkl")
    drive_files = list_drive_files()
    
    # Try downloading from Drive first
    print(f"[INFO] Checking Drive for cached Mel data: {cfg.DRIVE_MEL_CACHE}")
    if cfg.DRIVE_MEL_CACHE in drive_files:
        if load_from_drive(cfg.DRIVE_MEL_CACHE, local_cache):
            try:
                with open(local_cache, 'rb') as f:
                    data = pickle.load(f)
                    if len(data) > 0:
                        print(f"[INFO] Loaded cached Mel data from Drive: {len(data)} segments")
                        return data
                    else:
                        print("[INFO] Drive cache is empty, will rebuild...")
            except Exception as e:
                print(f"[WARNING] Could not load Drive cache: {e}")
    
    # Check local cache
    if os.path.exists(local_cache):
        try:
            with open(local_cache, 'rb') as f:
                data = pickle.load(f)
                if len(data) > 0:
                    print(f"[INFO] Loading local cached Mel data: {len(data)} segments")
                    print("[INFO] Uploading local cache to Drive...")
                    save_to_drive(local_cache, cfg.DRIVE_MEL_CACHE)
                    return data
                else:
                    print("[INFO] Local cache empty, rebuilding...")
                    os.remove(local_cache)
        except:
            print("[INFO] Local cache corrupt, rebuilding...")
            if os.path.exists(local_cache):
                os.remove(local_cache)
    
    # Process from scratch
    print("[INFO] No valid cache found. Processing from scratch...")
    
    # Ensure GTZAN is extracted
    extract_gtzan()
    
    # Collect all wav files
    wav_files = []
    for root, dirs, files in os.walk(cfg.LOCAL_EXTRACT_DIR):
        for file in files:
            if file.endswith('.wav'):
                wav_files.append(os.path.join(root, file))
    
    print(f"[INFO] Found {len(wav_files)} total wav files")
    
    if len(wav_files) == 0:
        print("[ERROR] No wav files found. Please check GTZAN dataset.")
        sys.exit(1)
    
    # Build genre mapping
    genre_files = {genre: [] for genre in GENRES}
    for wav_path in wav_files:
        parent = os.path.basename(os.path.dirname(wav_path)).lower()
        filename = os.path.basename(wav_path).lower()
        
        found = False
        for genre in GENRES:
            if genre in parent or filename.startswith(genre):
                genre_files[genre].append(wav_path)
                found = True
                break
        if not found:
            print(f"[WARNING] Could not classify: {wav_path}")
    
    for genre in GENRES:
        print(f"[INFO] {genre}: {len(genre_files[genre])} files")
    
    # Process files
    all_data = []
    for genre_idx, genre in enumerate(GENRES):
        for audio_file in tqdm(genre_files[genre], desc=f"Processing {genre}"):
            try:
                audio, sr = librosa.load(audio_file, sr=cfg.SAMPLE_RATE, mono=True)
                segments = segment_audio(audio, cfg.SAMPLE_RATE)
                for seg in segments:
                    if len(seg) == cfg.SEGMENT_SAMPLES:
                        mel = compute_mel_spectrogram(seg, cfg.SAMPLE_RATE).T
                        all_data.append((mel, genre_idx))
            except Exception as e:
                print(f"[ERROR] {audio_file}: {e}")
    
    print(f"[INFO] Total segments: {len(all_data)}")
    
    # Save to local cache
    with open(local_cache, 'wb') as f:
        pickle.dump(all_data, f)
    print(f"[INFO] Saved to local cache: {local_cache}")
    
    # Upload to Drive for future sessions
    print("[INFO] Uploading cache to Drive (this may take a while)...")
    save_to_drive(local_cache, cfg.DRIVE_MEL_CACHE)
    print("[INFO] Cache uploaded to Drive successfully")
    
    return all_data

# ============================================================================
# Model Definition (Same as Short-chunk ResNet but variable input channels)
# ============================================================================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ShortChunkResNet(nn.Module):
    """Short-chunk ResNet as described in Won et al. 2020."""
    def __init__(self, n_classes=10, in_channels=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, n_classes)
    
    def _make_layer(self, in_channels, out_channels, n_blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, n_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ============================================================================
# Dataset Class
# ============================================================================

class GTZANDataset(Dataset):
    def __init__(self, data, indices):
        self.data = [data[i] for i in indices]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        mel, label = self.data[idx]
        # Add channel dimension: (time, freq) -> (1, time, freq)
        mel = torch.FloatTensor(mel).unsqueeze(0)
        return mel, label

# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in tqdm(loader, desc="Training", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    return total_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Evaluating", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    accuracy = 100. * correct / total
    macro_f1 = f1_score(all_targets, all_preds, average='macro')
    per_genre_f1 = f1_score(all_targets, all_preds, average=None)
    
    return total_loss / len(loader), accuracy, macro_f1, per_genre_f1, all_preds, all_targets

# ============================================================================
# Main Execution
# ============================================================================

def main():
    print("\n" + "="*60)
    print("Experiment 2: Mel Spectrogram Baseline (Ablation Variant A)")
    print("="*60)
    
    device = torch.device('cuda')
    print(f"Device: {device}")
    
    # Load data (with Drive caching)
    all_data = load_gtzan_data()
    
    # Shuffle
    np.random.seed(42)
    indices = np.random.permutation(len(all_data))
    all_data = [all_data[i] for i in indices]
    
    n_samples = len(all_data)
    fold_size = n_samples // cfg.N_FOLDS
    
    # Results storage
    cv_results = {
        'fold_accuracies': [],
        'fold_macro_f1': [],
        'fold_per_genre_f1': [],
        'all_preds': [],
        'all_targets': []
    }
    
    # Main checkpoint file
    main_checkpoint = os.path.join(cfg.CHECKPOINT_DIR, 'main_checkpoint.pth')
    start_fold = 0
    
    # Try downloading main checkpoint from Drive
    if load_from_drive(cfg.DRIVE_MAIN_CHECKPOINT, main_checkpoint):
        try:
            checkpoint = safe_torch_load(main_checkpoint)
            start_fold = checkpoint['fold'] + 1
            cv_results = checkpoint['cv_results']
            print(f"[INFO] Resuming from fold {start_fold} (loaded from Drive)")
        except Exception as e:
            print(f"[WARNING] Could not load Drive checkpoint: {e}")
    
    # Cross-validation loop
    for fold in range(start_fold, cfg.N_FOLDS):
        print(f"\n{'='*40}")
        print(f"Fold {fold+1}/{cfg.N_FOLDS}")
        print(f"{'='*40}")
        
        # Split data
        test_start = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < cfg.N_FOLDS - 1 else n_samples
        
        test_indices = list(range(test_start, test_end))
        train_indices = list(range(0, test_start)) + list(range(test_end, n_samples))
        
        train_dataset = GTZANDataset(all_data, train_indices)
        test_dataset = GTZANDataset(all_data, test_indices)
        
        train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=2)
        
        print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
        
        # Initialize model
        model = ShortChunkResNet(n_classes=cfg.N_CLASSES, in_channels=cfg.IN_CHANNELS).to(device)
        optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Epoch checkpoint for this fold
        epoch_checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, f'epoch_checkpoint_fold{fold}.pth')
        drive_epoch_checkpoint = f"epoch_checkpoint_mel_fold{fold}.pth"
        start_epoch = 0
        best_val_acc = 0
        patience_counter = 0
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        # Try to download epoch checkpoint from Drive
        if load_from_drive(drive_epoch_checkpoint, epoch_checkpoint_path):
            try:
                epoch_ckpt = safe_torch_load(epoch_checkpoint_path)
                start_epoch = epoch_ckpt['epoch'] + 1
                model.load_state_dict(epoch_ckpt['model_state_dict'])
                optimizer.load_state_dict(epoch_ckpt['optimizer_state_dict'])
                scheduler.load_state_dict(epoch_ckpt['scheduler_state_dict'])
                best_val_acc = epoch_ckpt['best_val_acc']
                patience_counter = epoch_ckpt['patience_counter']
                history = epoch_ckpt['history']
                print(f"[INFO] Resuming fold {fold+1} from epoch {start_epoch} (loaded from Drive)")
            except Exception as e:
                print(f"[WARNING] Could not load epoch checkpoint: {e}")
        
        # Training loop
        for epoch in range(start_epoch, cfg.N_EPOCHS):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, val_macro_f1, _, _, _ = evaluate(model, test_loader, criterion, device)
            scheduler.step(val_loss)
            
            # Update history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1:3d}/{cfg.N_EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Macro F1: {val_macro_f1:.4f}")
            
            # Update best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, f'best_model_fold{fold}.pth'))
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save epoch checkpoint (EVERY 2 epochs for safety)
            if (epoch + 1) % 2 == 0 or epoch == cfg.N_EPOCHS - 1:
                epoch_checkpoint = {
                    'fold': fold,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_acc': best_val_acc,
                    'patience_counter': patience_counter,
                    'history': history,
                }
                torch.save(epoch_checkpoint, epoch_checkpoint_path)
                save_to_drive(epoch_checkpoint_path, drive_epoch_checkpoint)
            
            # Early stopping
            if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Fold complete - evaluate best model
        best_model_path = os.path.join(cfg.CHECKPOINT_DIR, f'best_model_fold{fold}.pth')
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path))
        _, val_acc, val_macro_f1, per_genre_f1, preds, targets = evaluate(model, test_loader, criterion, device)
        
        cv_results['fold_accuracies'].append(val_acc)
        cv_results['fold_macro_f1'].append(val_macro_f1)
        cv_results['fold_per_genre_f1'].append(per_genre_f1)
        cv_results['all_preds'].extend(preds)
        cv_results['all_targets'].extend(targets)

        # Track best fold for final model upload
        print(f"\nFold {fold+1} Results: Accuracy = {val_acc:.2f}%, Macro F1 = {val_macro_f1:.4f}")
        
        # Clean up epoch checkpoint
        if os.path.exists(epoch_checkpoint_path):
            os.remove(epoch_checkpoint_path)
        
        # Save main checkpoint
        main_checkpoint_data = {'fold': fold, 'cv_results': cv_results}
        torch.save(main_checkpoint_data, main_checkpoint)
        save_to_drive(main_checkpoint, cfg.DRIVE_MAIN_CHECKPOINT)
        
        # Upload fold model
        if os.path.exists(best_model_path):
            save_to_drive(best_model_path, f'model_02_mel_baseline_fold{fold}.pth')
    
    # ========================================================================
    # Final Results
    # ========================================================================
    
    mean_acc = np.mean(cv_results['fold_accuracies'])
    std_acc = np.std(cv_results['fold_accuracies'])
    mean_macro_f1 = np.mean(cv_results['fold_macro_f1'])
    std_macro_f1 = np.std(cv_results['fold_macro_f1'])
    
    overall_preds = cv_results['all_preds']
    overall_targets = cv_results['all_targets']
    overall_accuracy = 100. * np.mean(np.array(overall_preds) == np.array(overall_targets))
    overall_macro_f1 = f1_score(overall_targets, overall_preds, average='macro')
    per_genre_f1_final = f1_score(overall_targets, overall_preds, average=None)
    
    print("\n" + "="*60)
    print("Final Results - Mel Spectrogram Baseline")
    print("="*60)
    print(f"10-fold CV Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}")
    print(f"10-fold CV Macro F1: {mean_macro_f1:.4f} ± {std_macro_f1:.4f}")
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"Overall Macro F1: {overall_macro_f1:.4f}")
    print("\nPer-genre F1 scores:")
    for genre, f1 in zip(GENRES, per_genre_f1_final):
        print(f"  {genre:10s}: {f1:.4f}")
    
    # Save metrics
    metrics = {
        'input_representation': 'Mel spectrogram',
        'mean_accuracy': float(mean_acc),
        'std_accuracy': float(std_acc),
        'mean_macro_f1': float(mean_macro_f1),
        'std_macro_f1': float(std_macro_f1),
        'overall_accuracy': float(overall_accuracy),
        'overall_macro_f1': float(overall_macro_f1),
        'per_genre_f1': {genre: float(f1) for genre, f1 in zip(GENRES, per_genre_f1_final)},
        'fold_accuracies': cv_results['fold_accuracies'],
        'fold_macro_f1': cv_results['fold_macro_f1']
    }
    
    with open(os.path.join(cfg.RESULTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plot confusion matrix (fig_02_01_confusion_matrix.png)
    cm = confusion_matrix(overall_targets, overall_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=GENRES, yticklabels=GENRES)
    plt.title(f'Confusion Matrix - Mel Spectrogram (Overall Accuracy: {overall_accuracy:.2f}%)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.RESULTS_DIR, 'fig_02_01_confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Plot per-genre F1 (fig_02_02_per_genre_f1.png)
    plt.figure(figsize=(12, 6))
    bars = plt.bar(GENRES, per_genre_f1_final, color='steelblue')
    plt.axhline(y=overall_macro_f1, color='red', linestyle='--', label=f'Macro F1 = {overall_macro_f1:.4f}')
    plt.ylim(0, 1)
    plt.title('Per-Genre F1 Score - Mel Spectrogram')
    plt.xlabel('Genre')
    plt.ylabel('F1 Score')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    for bar, val in zip(bars, per_genre_f1_final):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.RESULTS_DIR, 'fig_02_02_per_genre_f1.png'), dpi=300)
    plt.close()
    
    # Training curve summary (fig_02_03_training_curve.png)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.bar(range(1, cfg.N_FOLDS + 1), cv_results['fold_accuracies'])
    plt.axhline(y=mean_acc, color='r', linestyle='--', label=f'Mean: {mean_acc:.2f}%')
    plt.xlabel('Fold')
    plt.ylabel('Accuracy (%)')
    plt.title('10-Fold CV Accuracy - Mel')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.bar(range(1, cfg.N_FOLDS + 1), cv_results['fold_macro_f1'])
    plt.axhline(y=mean_macro_f1, color='r', linestyle='--', label=f'Mean: {mean_macro_f1:.4f}')
    plt.xlabel('Fold')
    plt.ylabel('Macro F1')
    plt.title('10-Fold CV Macro F1 - Mel')
    plt.legend()
    plt.tight_layout()
    plt.savefig('/content/fig_02_03_training_curve.png', dpi=150)
    plt.close()
    
    # Save all results to Drive
    print("\n[INFO] Saving final results to Google Drive...")

    # Derive best fold from cv_results — works whether the loop
    # ran in this session or was fully resumed from checkpoint.
    best_overall_fold = int(np.argmax(cv_results['fold_accuracies']))
    best_overall_acc  = cv_results['fold_accuracies'][best_overall_fold]
    best_model_path_final = os.path.join(
        cfg.CHECKPOINT_DIR, f'best_model_fold{best_overall_fold}.pth')

    print(f"[INFO] Best fold: {best_overall_fold + 1}  "
          f"(acc={best_overall_acc:.2f}%)")

    # best_model_fold{n}.pth is saved locally during training.
    # If this is a resumed session the file may not exist locally —
    # download it from Drive if needed.
    if not os.path.exists(best_model_path_final):
        print(f"[INFO] best_model_fold{best_overall_fold}.pth not found "
              f"locally — downloading from Drive...")
        drive_fold_name = f'model_02_mel_baseline_fold{best_overall_fold}.pth'
        ok = load_from_drive(drive_fold_name, best_model_path_final)
        if not ok:
            print(f"[ERROR] Could not download {drive_fold_name} from Drive.")
            print("[ERROR] Re-run the full training to regenerate fold models.")
            sys.exit(1)

    # Reload best fold model for final upload
    final_model = ShortChunkResNet(
        n_classes=cfg.N_CLASSES,
        in_channels=cfg.IN_CHANNELS
    ).to(device)
    final_model.load_state_dict(
        torch.load(best_model_path_final, weights_only=False)
    )
    final_model.eval()
    print("[INFO] Best fold model loaded successfully.")

    # Primary model upload (programme-02 naming)
    torch.save(final_model.state_dict(), '/content/final_model.pth')
    save_to_drive('/content/final_model.pth', cfg.DRIVE_MODEL_PATH)

    # Ablation canonical upload — required by 05_exp4_ablation.py
    save_to_drive('/content/final_model.pth', cfg.DRIVE_ABLATION_MODEL_PATH)
    print(f"[INFO] Uploaded {cfg.DRIVE_ABLATION_MODEL_PATH} for Experiment 4 ablation.")

    os.remove('/content/final_model.pth')

    save_to_drive(os.path.join(cfg.RESULTS_DIR, 'metrics.json'), cfg.DRIVE_METRICS_PATH)
    save_to_drive(os.path.join(cfg.RESULTS_DIR, 'fig_02_01_confusion_matrix.png'), cfg.DRIVE_CONFUSION_MATRIX)
    save_to_drive(os.path.join(cfg.RESULTS_DIR, 'fig_02_02_per_genre_f1.png'), cfg.DRIVE_PER_GENRE_F1)
    save_to_drive('/content/fig_02_03_training_curve.png', cfg.DRIVE_TRAINING_CURVE)
    os.remove('/content/fig_02_03_training_curve.png')
    
    # Clean up
    if os.path.exists(main_checkpoint):
        os.remove(main_checkpoint)
    
    # --- Sync to ensure all writes are flushed ---
    print("\n[SYNC] Flushing file system buffers...")
    os.sync()
    print("[SYNC] Complete.")
    
    print("\n[INFO] Experiment 2 completed successfully!")
    print("\n" + "="*60)
    print("Mel Baseline Results (for Table 1 in paper):")
    print("="*60)
    print("CNN + Mel | Mel spectrogram | {:.2f} ± {:.2f} | {:.4f} ± {:.4f}".format(
        mean_acc, std_acc, mean_macro_f1, std_macro_f1))
    print("CQT baseline (label-smoothed): 97.36 ± 0.68 | 0.9736 ± 0.0071")
    print("See hgradcam_locked_sections.tex for complete Table 1 LaTeX.")


if __name__ == "__main__":
    main()