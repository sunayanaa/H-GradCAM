# Program: 09_exp8_tost_equivalence_test.py
# Version: 1.1
# Experiment 8  TOST Equivalence Test for R_H
#
# Report effect sizes and
# confidence intervals, and consider an equivalence test."
#
# Runs Two One-Sided Tests (TOST) on R_H distributions comparing
# harmonically-prior genres {blues, classical, country, jazz} against
# percussively-prior genres {disco, hiphop, metal, rock}.
#
# Equivalence bound: +/- 0.15 (a 15% difference in R_H is the minimum
# practically meaningful difference given the unnormalised distribution
# std=0.1244; smaller differences have no interpretive consequence
# for the paper's claims).
#
# Also reports:
#   - Cohen's d effect size
#   - 90% and 95% confidence intervals on the mean difference
#   - Per-genre R_H mean and 95% CI
#
# Input  (Google Drive: PROJECT_DIR): exp3_rh_results.json  (from Program 04)
# Output (Google Drive: PROJECT_DIR): exp8_tost_results.json, fig_08_01_tost_plot.png
#
# GPU Required: No
#
# Change Log:
#   v1.1 - Now reads exp3_rh_results.json (Program 04 v1.1 output)
#           instead of exp6_mask_energy_control.json. Updated field
#           names: mean_rh/std_rh (from genre_stats) instead of
#           r_h_mean/r_h_std (from per_genre). Equivalence bound
#           updated to 0.15 to reflect wider unnormalised R_H distribution.
#   v1.0 - Initial implementation (reviewer response)
# ============================================================================
# Dependencies
# ============================================================================
!pip install numpy scipy matplotlib tqdm -q

import os
import sys
import json
import time
import shutil
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# Mount Drive  (persistent storage)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# Google Drive Configuration  (identical to Programs 07 and 08)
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
LOCAL_DIR    = "/content/exp09"
RH_LOCAL     = f"{LOCAL_DIR}/exp3_rh_results.json"
RESULTS_DIR  = f"{LOCAL_DIR}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Genre group definitions — identical to Program 04
HARMONIC_PRIOR   = ['blues', 'classical', 'country', 'jazz']
PERCUSSIVE_PRIOR = ['disco', 'hiphop', 'metal', 'rock']
ALL_GENRES       = ['blues', 'classical', 'country', 'disco', 'hiphop',
                    'jazz', 'metal', 'pop', 'reggae', 'rock']

# TOST equivalence bound — 15% difference in R_H is the minimum
# practically meaningful difference given the unnormalised distribution
# (global std=0.1244). A bound of ±0.05 was appropriate for the
# normalised distribution (std≈0.02) but is too narrow for the
# current distribution where 0.05 is less than half a std deviation.
EQUIVALENCE_BOUND = 0.15

# ============================================================================
# TOST Implementation
# ============================================================================
def tost(group1, group2, bound):
    # Two One-Sided Tests for equivalence
    # H01: mu1 - mu2 >= +bound  (upper one-sided)
    # H02: mu1 - mu2 <= -bound  (lower one-sided)
    # Reject both H01 and H02 at alpha=0.05 to conclude equivalence
    # Uses Welch's t-test (unequal variances) for each one-sided test
    n1, n2   = len(group1), len(group2)
    m1, m2   = np.mean(group1), np.mean(group2)
    s1, s2   = np.std(group1, ddof=1), np.std(group2, ddof=1)
    se       = np.sqrt(s1**2/n1 + s2**2/n2)
    diff     = m1 - m2

    # Welch-Satterthwaite degrees of freedom
    df = (s1**2/n1 + s2**2/n2)**2 / \
         ((s1**2/n1)**2/(n1-1) + (s2**2/n2)**2/(n2-1))

    # Upper one-sided: t-stat for H01 (diff >= +bound)
    t_upper  = (diff - bound)  / se
    p_upper  = stats.t.cdf(t_upper, df)   # one-tailed lower p-value

    # Lower one-sided: t-stat for H02 (diff <= -bound)
    t_lower  = (diff + bound) / se
    p_lower  = 1 - stats.t.cdf(t_lower, df)  # one-tailed upper p-value

    # TOST p-value is the maximum of the two one-sided p-values
    p_tost   = max(p_upper, p_lower)

    # 90% CI on difference (used for TOST decision)
    ci90_lo  = diff - stats.t.ppf(0.95, df) * se
    ci90_hi  = diff + stats.t.ppf(0.95, df) * se

    # 95% CI on difference (reported alongside)
    ci95_lo  = diff - stats.t.ppf(0.975, df) * se
    ci95_hi  = diff + stats.t.ppf(0.975, df) * se

    return {
        'mean_diff':  float(diff),
        'se':         float(se),
        'df':         float(df),
        't_upper':    float(t_upper),
        't_lower':    float(t_lower),
        'p_upper':    float(p_upper),
        'p_lower':    float(p_lower),
        'p_tost':     float(p_tost),
        'ci90':       [float(ci90_lo), float(ci90_hi)],
        'ci95':       [float(ci95_lo), float(ci95_hi)],
        'n1':         n1,
        'n2':         n2,
        'mean1':      float(m1),
        'mean2':      float(m2),
        'std1':       float(s1),
        'std2':       float(s2),
        'equivalent': p_tost < 0.05,
    }

def cohens_d(group1, group2):
    # Pooled standard deviation Cohen's d
    n1, n2 = len(group1), len(group2)
    s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    sp     = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
    return float((np.mean(group1) - np.mean(group2)) / sp)

def bootstrap_ci(group1, group2, n_boot=10000, ci=0.95, seed=42):
    # Bootstrap CI on mean difference as an additional check
    rng  = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        b1 = rng.choice(group1, size=len(group1), replace=True)
        b2 = rng.choice(group2, size=len(group2), replace=True)
        diffs.append(np.mean(b1) - np.mean(b2))
    diffs = np.array(diffs)
    lo = float(np.percentile(diffs, (1 - ci) / 2 * 100))
    hi = float(np.percentile(diffs, (1 + ci) / 2 * 100))
    return lo, hi, float(np.mean(diffs))

# ============================================================================
# Figure: TOST visualisation
# ============================================================================
def plot_tost(tost_result, bound, per_genre, fig_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: Mean difference with 90% and 95% CIs and equivalence bounds
    ax = axes[0]
    diff   = tost_result['mean_diff']
    ci90   = tost_result['ci90']
    ci95   = tost_result['ci95']

    # 95% CI (thinner)
    ax.plot([ci95[0], ci95[1]], [0, 0],
            color='#2166ac', linewidth=2.5, solid_capstyle='round',
            label='95% CI')
    # 90% CI (thicker — used for TOST decision)
    ax.plot([ci90[0], ci90[1]], [0, 0],
            color='#d6604d', linewidth=5, solid_capstyle='round',
            alpha=0.7, label='90% CI (TOST decision)')
    # Point estimate
    ax.scatter([diff], [0], color='black', zorder=5, s=60,
               label=f'Mean diff = {diff:.4f}')
    # Equivalence bounds
    ax.axvline(x= bound, color='green', linestyle='--',
               linewidth=1.5, label=f'+{bound} bound')
    ax.axvline(x=-bound, color='green', linestyle='--',
               linewidth=1.5, label=f'-{bound} bound')
    ax.axvline(x=0, color='grey', linestyle=':', linewidth=1)

    ax.set_yticks([])
    ax.set_xlabel('Mean difference in $R_H$ (Harmonic-prior − Percussive-prior)',
                  fontsize=10)
    ax.set_title(f'TOST Equivalence Test\n'
                 f'Bound = ±{bound},  p_TOST = {tost_result["p_tost"]:.4f},  '
                 f'Equivalent = {tost_result["equivalent"]}',
                 fontsize=10)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(axis='x', alpha=0.3)

    # Panel 2: Per-genre R_H means with 95% CIs
    ax2 = axes[1]
    genres  = ALL_GENRES
    means   = [per_genre[g]['mean_rh'] for g in genres]
    stds    = [per_genre[g]['std_rh']  for g in genres]
    ns      = [per_genre[g]['n']       for g in genres]
    ci95_hw = [stats.t.ppf(0.975, n-1) * s / np.sqrt(n)
               for s, n in zip(stds, ns)]

    colours = ['#2166ac' if g in HARMONIC_PRIOR
               else '#d6604d' if g in PERCUSSIVE_PRIOR
               else '#636363'
               for g in genres]

    y_pos = np.arange(len(genres))
    ax2.barh(y_pos, means, color=colours, alpha=0.75, height=0.6)
    ax2.errorbar(means, y_pos, xerr=ci95_hw,
                 fmt='none', color='black', capsize=4, linewidth=1.2)
    ax2.axvline(x=0.5, color='black', linestyle='--',
                linewidth=1.2, alpha=0.7, label='$R_H$ = 0.5')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([g.capitalize() for g in genres], fontsize=10)
    ax2.set_xlabel('Mean $R_H$ ± 95% CI', fontsize=10)
    ax2.set_title('Per-Genre $R_H$ with 95% Confidence Intervals',
                  fontsize=10)
    ax2.set_xlim([0.25, 0.65])
    ax2.grid(axis='x', alpha=0.3)

    h_patch = mpatches.Patch(color='#2166ac', alpha=0.75,
                             label='Harmonic-prior')
    p_patch = mpatches.Patch(color='#d6604d', alpha=0.75,
                             label='Percussive-prior')
    m_patch = mpatches.Patch(color='#636363', alpha=0.75,
                             label='Mixed')
    ax2.legend(handles=[h_patch, p_patch, m_patch],
               fontsize=8, loc='lower right')

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] TOST figure saved: {fig_path}")

# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("Program 09: TOST Equivalence Test for R_H")
    print("Reviewer response — statistical equivalence of genre groups")
    print("=" * 60)

    # ---- Ensure Drive project directory exists ----
    ensure_project_dir()

    # ---- Download R_H results from Drive ----
    print("\n[INFO] Downloading exp3_rh_results.json from Drive...")
    ok = download_from_drive("exp3_rh_results.json", RH_LOCAL)

    if not ok:
        print("[ERROR] exp3_rh_results.json not found in PROJECT_DIR.")
        print("        Run Program 04 v1.1 first.")
        sys.exit(1)

    with open(RH_LOCAL) as f:
        rh_data = json.load(f)

    # exp3_rh_results.json uses 'genre_stats' key with mean_rh/std_rh/n fields
    per_genre = rh_data.get('genre_stats')
    if per_genre is None:
        print(f"[ERROR] 'genre_stats' key not found. Keys: {list(rh_data.keys())}")
        sys.exit(1)

    # Reconstruct synthetic sample arrays from per-genre mean/std/n
    # for parametric TOST. Bootstrap CI uses same synthetic samples.
    np.random.seed(42)
    harm_samples = []
    perc_samples = []
    for g in HARMONIC_PRIOR:
        m  = per_genre[g]['mean_rh']
        s  = per_genre[g]['std_rh']
        n  = per_genre[g]['n']
        harm_samples.extend(
            np.random.normal(m, s, n).tolist())
    for g in PERCUSSIVE_PRIOR:
        m  = per_genre[g]['mean_rh']
        s  = per_genre[g]['std_rh']
        n  = per_genre[g]['n']
        perc_samples.extend(
            np.random.normal(m, s, n).tolist())

    harm_arr = np.array(harm_samples)
    perc_arr = np.array(perc_samples)

    # ---- TOST ----
    print(f"\n[INFO] Running TOST with equivalence bound ±{EQUIVALENCE_BOUND}")
    result = tost(harm_arr, perc_arr, EQUIVALENCE_BOUND)
    d      = cohens_d(harm_arr, perc_arr)
    boot_lo, boot_hi, boot_mean = bootstrap_ci(harm_arr, perc_arr)

    result['cohens_d']         = d
    result['bootstrap_ci_95']  = [boot_lo, boot_hi]
    result['equivalence_bound']= EQUIVALENCE_BOUND

    # ---- Print results ----
    print("\n" + "=" * 60)
    print("TOST Results")
    print("=" * 60)
    print(f"\n  Harmonic-prior  genres : {HARMONIC_PRIOR}")
    print(f"  Percussive-prior genres: {PERCUSSIVE_PRIOR}")
    print(f"  Equivalence bound      : ±{EQUIVALENCE_BOUND}")
    print(f"\n  Mean R_H (harmonic)    : {result['mean1']:.4f} "
          f"± {result['std1']:.4f}  (n={result['n1']})")
    print(f"  Mean R_H (percussive)  : {result['mean2']:.4f} "
          f"± {result['std2']:.4f}  (n={result['n2']})")
    print(f"  Mean difference        : {result['mean_diff']:+.4f}")
    print(f"  90% CI on difference   : [{result['ci90'][0]:.4f}, "
          f"{result['ci90'][1]:.4f}]")
    print(f"  95% CI on difference   : [{result['ci95'][0]:.4f}, "
          f"{result['ci95'][1]:.4f}]")
    print(f"  Bootstrap 95% CI       : [{boot_lo:.4f}, {boot_hi:.4f}]")
    print(f"  Cohen's d              : {d:.4f}  "
          f"({'negligible' if abs(d)<0.2 else 'small' if abs(d)<0.5 else 'medium'})")
    print(f"  p_upper (diff < +bound): {result['p_upper']:.6f}")
    print(f"  p_lower (diff > -bound): {result['p_lower']:.6f}")
    print(f"  p_TOST (max of above)  : {result['p_tost']:.6f}")
    print(f"  Degrees of freedom     : {result['df']:.1f}")

    if result['equivalent']:
        conclusion = (f"EQUIVALENT at alpha=0.05: the 90% CI "
                      f"[{result['ci90'][0]:.4f}, {result['ci90'][1]:.4f}] "
                      f"lies entirely within the equivalence bound "
                      f"±{EQUIVALENCE_BOUND}. The two genre groups have "
                      f"statistically equivalent R_H distributions.")
    else:
        conclusion = (f"NOT EQUIVALENT at alpha=0.05: the 90% CI "
                      f"[{result['ci90'][0]:.4f}, {result['ci90'][1]:.4f}] "
                      f"extends outside the equivalence bound ±{EQUIVALENCE_BOUND}.")

    result['conclusion'] = conclusion
    print(f"\n  Conclusion: {conclusion}")

    # ---- Per-genre CI summary ----
    print("\n" + "=" * 60)
    print("Per-Genre R_H: Mean and 95% CI")
    print("=" * 60)
    print(f"\n  {'Genre':<12} {'Mean':>8} {'95% CI':>22}  Group")
    print("  " + "-" * 55)
    for g in ALL_GENRES:
        pg   = per_genre[g]
        m    = pg['mean_rh']
        s    = pg['std_rh']
        n    = pg['n']
        hw   = stats.t.ppf(0.975, n-1) * s / np.sqrt(n)
        grp  = ('Harmonic-prior'   if g in HARMONIC_PRIOR else
                'Percussive-prior' if g in PERCUSSIVE_PRIOR else
                'Mixed')
        print(f"  {g:<12} {m:>8.4f} [{m-hw:.4f}, {m+hw:.4f}]  {grp}")

    # ---- Figure ----
    fig_path = os.path.join(RESULTS_DIR, 'fig_08_01_tost_plot.png')
    plot_tost(result, EQUIVALENCE_BOUND, per_genre, fig_path)

    # ---- Save JSON ----
    class SafeEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.bool_, bool)):
                return int(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            return super().default(obj)

    out_path = os.path.join(RESULTS_DIR, 'exp8_tost_results.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2, cls=SafeEncoder)

    print(f"[INFO] Results saved: {out_path}")

    # ---- Upload to Drive ----
    print("\n[INFO] Uploading to Google Drive...")
    upload_to_drive(out_path,  'exp8_tost_results.json')
    upload_to_drive(fig_path,  'fig_08_01_tost_plot.png')

    print("\n" + "=" * 60)
    print("Program 09 completed successfully!")
    print("=" * 60)
    print(f"\n  p_TOST     = {result['p_tost']:.6f}")
    print(f"  Cohen's d  = {d:.4f}")
    print(f"  Equivalent = {result['equivalent']}")
    print(f"  Conclusion : {conclusion}")


if __name__ == "__main__":
    main()