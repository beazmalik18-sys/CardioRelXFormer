"""
STAGE 5: MULTI-DOMAIN FEATURE EXTRACTION (paper Section 4.5, Eq. 9-11)

As in the paper, descriptors are derived from each segmented beat H_i and from each of its
K = 5 VMD intrinsic mode functions (Stage 4); every descriptor is obtained per beat and then
averaged across the beats of the record.

  F_i^TS (Eq. 9)  : mean, RMS, standard deviation, energy, peak-to-peak amplitude, RR interval,
                    skewness, kurtosis, variance
  F_i^FT (Eq. 10) : power spectral density (total power), dominant frequency, spectral centroid,
                    spectral bandwidth, spectral entropy, wavelet energy, wavelet entropy
  F_i^NL          : permutation entropy, sample entropy, fractal dimension (Higuchi),
                    Hjorth mobility, Hjorth complexity
  F_i    (Eq. 11) : [F_i^TS, F_i^FT, F_i^NL]

Columns: beat_<descriptor> (the beat H_i), imf1_<descriptor> ... imf5_<descriptor> (its IMFs) and
rr_ms (RR interval, a beat-level timing measure shared by the beat and its modes).

Input     : Stage 4 beats, beat IMFs and RR intervals + Stage 2 labels
Output    : workdir/stage05/ECG_Stage5_Features.csv  (one row per record, with label)
            workdir/stage05/figures/fig05..fig09_*.png
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import pywt
from joblib import Parallel, delayed
from scipy import stats, signal as sg

from ecg_pipeline.common import stage_dir, fig_dir, load_stage2

WAVELET_NAME, WAVELET_LEVEL = "db4", 4
PE_ORDER, PE_DELAY = 3, 1
SE_M, SE_R = 2, 0.2
HIGUCHI_KMAX = 10


# ---------------- feature functions ----------------
def psd(x, fs):
    return sg.welch(x, fs=fs, nperseg=min(len(x), 256))


def spectral(freqs, p):
    tot = p.sum()
    dom = float(freqs[np.argmax(p)]) if p.size else np.nan
    if tot == 0:
        return dom, np.nan, np.nan, np.nan
    cen = float((freqs * p).sum() / tot)
    bw = float(np.sqrt((((freqs - cen) ** 2) * p).sum() / tot))
    q = p / (tot + 1e-12); q = q[q > 0]
    ent = float(-(q * np.log2(q)).sum() / np.log2(len(q))) if len(q) > 1 else np.nan
    return dom, cen, bw, ent


def wavelet_subbands(x):
    """Energy of each db4 sub-band [A_L, D_L, ..., D_1]."""
    lvl = max(1, min(WAVELET_LEVEL, pywt.dwt_max_level(len(x), pywt.Wavelet(WAVELET_NAME).dec_len)))
    coeffs = pywt.wavedec(x, WAVELET_NAME, level=lvl)
    names = ["A"] + [f"D{lvl - i}" for i in range(lvl)]
    return names, np.array([np.sum(c ** 2) for c in coeffs])


def wavelet_feats(x):
    """Wavelet energy and wavelet (Shannon) entropy of the relative sub-band energies."""
    _, e = wavelet_subbands(x)
    tot = e.sum() + 1e-12
    rel = e / tot; rel = rel[rel > 0]
    return float(tot), float(-(rel * np.log2(rel)).sum())


def permutation_entropy(x, order=PE_ORDER, delay=PE_DELAY):
    n = len(x) - (order - 1) * delay
    if n <= 0:
        return np.nan
    emb = np.stack([x[i * delay:i * delay + n] for i in range(order)], axis=1)
    _, counts = np.unique(np.argsort(emb, axis=1), axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() / np.log2(math.factorial(order)))


def sample_entropy(x, m=SE_M, r_factor=SE_R):
    x = np.asarray(x, dtype=float)
    r = r_factor * x.std()
    if len(x) < m + 2 or r == 0:
        return np.nan

    def count(mm):
        t = np.lib.stride_tricks.sliding_window_view(x, mm)
        c = 0
        for i in range(len(t) - 1):
            c += int(np.sum(np.max(np.abs(t[i + 1:] - t[i]), axis=1) <= r))
        return c

    B, A = count(m), count(m + 1)
    return float(-np.log(A / B)) if A > 0 and B > 0 else np.nan


def hjorth(x):
    dx, ddx = np.diff(x), np.diff(x, 2)
    v0, v1, v2 = x.var(), dx.var(), ddx.var()
    if v0 == 0 or v1 == 0:
        return np.nan, np.nan
    mob = np.sqrt(v1 / v0)
    return float(mob), float(np.sqrt(v2 / v1) / mob)


def higuchi_fd(x, kmax=HIGUCHI_KMAX):
    N = len(x)
    Lk = []
    for k in range(1, kmax + 1):
        Lm = []
        for m in range(k):
            idx = np.arange(1, int((N - m - 1) / k), dtype=int)
            if idx.size == 0:
                continue
            Lmk = np.abs(x[m + idx * k] - x[m + (idx - 1) * k]).sum()
            Lm.append(Lmk * (N - 1) / (idx.size * k) / k)
        if Lm:
            Lk.append(np.mean(Lm))
    Lk = np.array(Lk); Lk = Lk[Lk > 0]
    if Lk.size < 2:
        return np.nan
    k = np.arange(1, len(Lk) + 1)
    return float(np.polyfit(np.log(1.0 / k), np.log(Lk), 1)[0])


DESCRIPTORS = ["mean", "rms", "std", "energy", "p2p", "skewness", "kurtosis", "variance",
               "psd_power", "dominant_freq", "spectral_centroid", "spectral_bandwidth",
               "spectral_entropy", "wavelet_energy", "wavelet_entropy",
               "permutation_entropy", "sample_entropy", "fractal_dimension",
               "hjorth_mobility", "hjorth_complexity"]


def describe(x, fs):
    """All signal descriptors of Eq. 9-11 (except RR) for one beat or one IMF."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    f = {"mean": float(x.mean()), "rms": float(np.sqrt((x ** 2).mean())), "std": float(x.std()),
         "energy": float((x ** 2).sum()), "p2p": float(x.max() - x.min()),
         "skewness": float(stats.skew(x)), "kurtosis": float(stats.kurtosis(x)),
         "variance": float(x.var())}
    freqs, p = psd(x, fs)
    f["psd_power"] = float(np.trapezoid(p, freqs) if hasattr(np, "trapezoid") else np.trapz(p, freqs))
    f["dominant_freq"], f["spectral_centroid"], f["spectral_bandwidth"], f["spectral_entropy"] = spectral(freqs, p)
    f["wavelet_energy"], f["wavelet_entropy"] = wavelet_feats(x)
    f["permutation_entropy"] = permutation_entropy(x)
    f["sample_entropy"] = sample_entropy(x)
    f["fractal_dimension"] = higuchi_fd(x)
    f["hjorth_mobility"], f["hjorth_complexity"] = hjorth(x)
    return f


def extract_record(beats, modes, rr_ms, fs):
    """Descriptors of every beat and of each of its IMFs, averaged across beats (Section 4.5)."""
    sources = {"beat": beats}
    for k in range(modes.shape[1]):
        sources[f"imf{k + 1}"] = modes[:, k]
    out = {"rr_ms": float(np.nanmean(rr_ms)) if np.isfinite(rr_ms).any() else np.nan}
    for name, sig in sources.items():
        per_beat = pd.DataFrame([describe(b, fs) for b in sig])
        for d, v in per_beat.mean(skipna=True).items():
            out[f"{name}_{d}"] = float(v)
    return out


FEATURE_GROUPS = {     # beat-level descriptors shown in Figs. 5-9
    "Temporal": ["beat_mean", "beat_rms", "beat_std", "beat_energy", "beat_p2p", "rr_ms"],
    "Statistical": ["beat_skewness", "beat_kurtosis", "beat_variance"],
    "Frequency": ["beat_psd_power", "beat_dominant_freq", "beat_spectral_centroid",
                  "beat_spectral_bandwidth", "beat_spectral_entropy"],
    "Wavelet": ["beat_wavelet_energy", "beat_wavelet_entropy"],
    "Nonlinear": ["beat_permutation_entropy", "beat_sample_entropy", "beat_fractal_dimension",
                  "beat_hjorth_mobility", "beat_hjorth_complexity"],
}


# ---------------- figures 5-9 ----------------
def make_figures(df, sample_x, fs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    from pandas.plotting import parallel_coordinates
    fd = fig_dir(5)

    def z(d):
        return (d - d.mean()) / d.std().replace(0, 1)

    def kde_curves(ax, dz, cols, cmap):
        grid = np.linspace(max(-5, dz.min().min() - 1), min(8, dz.max().max() + 1), 500)
        colors = cmap(np.linspace(0.1, 0.9, len(cols)))
        return grid, colors

    # Fig 5 - temporal: ridgeline + PSD of sample record
    cols = [c for c in FEATURE_GROUPS["Temporal"] if c in df]
    d = df[cols].dropna(); dz = z(d)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    grid, colors = kde_curves(ax, dz, cols, plt.cm.viridis)
    for i, c in enumerate(cols):
        v = dz[c].values
        dens = gaussian_kde(v)(grid) if v.std() > 0 else np.zeros_like(grid)
        dens = dens / (dens.max() + 1e-12) * 1.0
        ax.fill_between(grid, i * 1.1, i * 1.1 + dens, color=colors[i], alpha=0.85, zorder=len(cols) - i)
        ax.plot(grid, i * 1.1 + dens, "k", lw=0.8, zorder=len(cols) - i)
        ax.text(grid[0], i * 1.1 + 0.15, c + " ", ha="right", fontsize=10, fontweight="bold")
    ax.set_yticks([]); ax.set_xlabel("Standardized value (z-score)")
    ax.set_title("Temporal feature distributions", fontweight="bold")
    freqs, p = psd(sample_x, fs)
    ax2.plot(freqs, p, color="#C44E52"); ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Power")
    ax2.set_title("Power spectral density (sample beat)", fontweight="bold"); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fd, "fig05_temporal_features.png"), dpi=200); plt.close()

    # Fig 6 - statistical: overlaid KDE
    cols = FEATURE_GROUPS["Statistical"]; d = df[cols].dropna(); dz = z(d)
    fig, ax = plt.subplots(figsize=(9, 6))
    grid = np.linspace(-4, 4, 500); colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(cols)))
    for i, c in enumerate(cols):
        v = dz[c].values
        if v.std() > 0:
            dens = gaussian_kde(v)(grid)
            ax.plot(grid, dens, color=colors[i], lw=2, label=c); ax.fill_between(grid, dens, color=colors[i], alpha=0.12)
    ax.set_xlabel("Standardized value (z-score)"); ax.set_ylabel("Density"); ax.legend(frameon=False)
    ax.set_title("Statistical feature distributions", fontweight="bold"); ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(os.path.join(fd, "fig06_statistical_features.png"), dpi=200); plt.close()

    # Fig 7 - frequency: parallel coordinates
    cols = FEATURE_GROUPS["Frequency"]; dz = z(df[cols].dropna())
    pdf = dz.sample(min(300, len(dz)), random_state=42).copy(); pdf["group"] = "records"
    fig, ax = plt.subplots(figsize=(10, 6))
    parallel_coordinates(pdf, "group", color=["#2a78d6"], alpha=0.15, linewidth=1, ax=ax)
    if ax.get_legend(): ax.get_legend().remove()
    ax.set_ylabel("Standardized value (z-score)")
    ax.set_title("Frequency-domain features (parallel coordinates)", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(fd, "fig07_frequency_features.png"), dpi=200); plt.close()

    # Fig 8 - wavelet: summary + sub-band energy of sample beat
    names, e = wavelet_subbands(sample_x)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, c, col in zip(axes[:2], ["beat_wavelet_entropy", "beat_wavelet_energy"], ["#2a78d6", "#eb6834"]):
        v = np.sort(df[c].dropna().values)
        ax.plot(v, color=col); ax.fill_between(range(len(v)), v, v.min(), color=col, alpha=0.12)
        ax.set_title(f"{c}\nmean {v.mean():.3g} ± {v.std():.3g}", fontweight="bold")
        ax.set_xlabel("records (sorted)"); ax.grid(alpha=0.3)
    axes[2].bar(names, e, color="#64B5CD")
    axes[2].set_title("Wavelet sub-band energy (sample beat)", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(fd, "fig08_wavelet_features.png"), dpi=200); plt.close()

    # Fig 9 - nonlinear: radial bars + Hjorth scatter
    cols = FEATURE_GROUPS["Nonlinear"]; d = df[cols].dropna()
    means = d.mean(); rng = (d.max() - d.min()).replace(0, 1)
    norm = (means - d.min()) / rng
    fig = plt.figure(figsize=(15, 7))
    ax = fig.add_subplot(1, 2, 1, polar=True)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
    ax.bar(ang, norm.values, width=0.55, color=plt.cm.viridis(np.linspace(0.1, 0.9, len(cols))),
           edgecolor="k", lw=0.5, alpha=0.85)
    for a, c, h in zip(ang, cols, norm.values):
        ax.text(a, h + 0.08, f"{means[c]:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=9); ax.set_yticklabels([]); ax.set_ylim(0, 1.15)
    ax.set_title("Nonlinear feature magnitudes (normalized mean)", fontweight="bold", pad=20)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(df["beat_hjorth_mobility"], df["beat_hjorth_complexity"], s=8, alpha=0.3, color="purple")
    ax2.set_xlabel("Hjorth mobility"); ax2.set_ylabel("Hjorth complexity")
    ax2.set_title("Hjorth mobility vs complexity", fontweight="bold"); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fd, "fig09_nonlinear_features.png"), dpi=200); plt.close()


def _one(i, beats, modes, rr_ms, fs):
    try:
        return i, extract_record(beats, modes, rr_ms, fs), None
    except Exception as e:
        return i, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type=int, default=-1)
    args = ap.parse_args()

    print("===== STAGE 5: BEAT-LEVEL MULTI-DOMAIN FEATURE EXTRACTION =====")
    labels = load_stage2(in_memory=False)["labels"]
    d4 = stage_dir(4)
    bi = np.load(os.path.join(d4, "beat_index.npz"))
    meta4 = np.load(os.path.join(d4, "vmd_meta.npz"))
    beats = np.load(os.path.join(d4, "beat_signals.npy"), mmap_mode="r")
    modes = np.load(os.path.join(d4, "beat_modes.npy"), mmap_mode="r")
    off, rr, fs, valid = bi["offsets"], bi["rr_ms"], bi["fs"], meta4["valid"]
    n = len(valid)

    t0 = time.time()
    res = Parallel(n_jobs=args.n_jobs, batch_size=16)(
        delayed(_one)(i, np.array(beats[off[i]:off[i + 1]]), np.array(modes[off[i]:off[i + 1]]),
                      rr[off[i]:off[i + 1]], float(fs[i]))
        for i in range(n) if valid[i])
    rows = {i: f for i, f, e in res if f is not None}
    for i, _, e in res:
        if e:
            print(f"  [warning] record {i}: {e}")
    df = pd.DataFrame([{"record_idx": i, "label": labels[i], "n_beats": int(off[i + 1] - off[i]),
                        **rows.get(i, {})} for i in range(n)])
    out = stage_dir(5)
    df.to_csv(os.path.join(out, "ECG_Stage5_Features.csv"), index=False)
    print(f"{len(rows)}/{n} records -> {df.shape[1] - 3} features "
          f"(20 descriptors x [beat + 5 IMFs] + RR; {time.time() - t0:.0f} s)")

    i0 = int(np.argmax(valid))
    make_figures(df, np.array(beats[off[i0]]).astype(float), float(fs[i0]))
    print(f"Stage 5 complete -> {out}")


if __name__ == "__main__":
    main()
