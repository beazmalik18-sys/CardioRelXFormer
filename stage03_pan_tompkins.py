"""
STAGE 3: PAN-TOMPKINS HEARTBEAT SEGMENTATION (paper Section 4.3, Eq. 5-6)
Technique : Pan-Tompkins QRS detector (low-pass -> high-pass -> derivative ->
            squaring -> moving-window integration -> threshold -> R-peak refinement
            in the enhanced signal)
Purpose   : Detect R-peaks, compute RR intervals / heart rate and the beat windows
            [R - 0.25 s, R + 0.40 s].
Input     : Stage 2 output (Python folder or MATLAB .mat)
Output    : workdir/stage03/ECG_Stage3_Output.npz
            workdir/stage03/figures/fig03_rpeak_detection.png
"""
import os
import time

import numpy as np
from scipy.signal import lfilter
from tqdm import tqdm

from ecg_pipeline.common import stage_dir, fig_dir, load_stage2, pack_ragged, save_json

DETECT_LEAD = 2      # 1-indexed (lead II)
MIN_RR_SEC = 0.25
PRE_SEC = 0.25
POST_SEC = 0.40


def manual_findpeaks(sig, min_height, min_dist):
    """Local maxima above min_height, keeping the tallest within min_dist samples."""
    cand = np.where((sig[1:-1] > sig[:-2]) & (sig[1:-1] >= sig[2:]) & (sig[1:-1] >= min_height))[0] + 1
    if cand.size == 0:
        return cand
    order = cand[np.argsort(-sig[cand])]
    keep = np.ones(order.size, dtype=bool)
    for i in range(order.size):
        if keep[i]:
            keep[i + 1:] &= np.abs(order[i + 1:] - order[i]) >= min_dist
    return np.sort(order[keep])


def pan_tompkins_detector(x, fs):
    x = np.asarray(x, dtype=float).flatten()
    N = len(x)
    xmax = np.max(np.abs(x)) + 1e-12

    # Low-pass: y[n] = 2y[n-1] - y[n-2] + x[n] - 2x[n-d] + x[n-2d]
    d = max(1, round(6 * fs / 200))
    b = np.zeros(2 * d + 1); b[0] += 1; b[d] -= 2; b[2 * d] += 1
    y1 = lfilter(b, [1, -2, 1], x)
    y1 = y1 / (np.max(np.abs(y1)) + 1e-12) * xmax

    # High-pass: y[n] = -y[n-1] + x[n] - 32x[n-1] + x[n-d] - x[n-d-1]
    d = max(1, round(16 * fs / 200))
    b = np.zeros(d + 2); b[0] += 1; b[1] -= 32; b[d] += 1; b[d + 1] -= 1
    y2 = lfilter(b, [1, 1], y1)
    filtered = y2 / (np.max(np.abs(y2)) + 1e-12) * xmax

    # Derivative (Eq. 5), squaring, moving-window integration (Eq. 6)
    diff_sig = np.convolve(filtered, np.array([1, 2, 0, -2, -1]) * (fs / 8.0), mode="same")
    win = max(1, round(0.150 * fs))
    integrated = np.convolve(diff_sig ** 2, np.ones(win) / win, mode="same")

    # Threshold from seconds 1-5 of the record
    ref_start, ref_end = min(round(fs), N - 1), min(N, round(5 * fs))
    seg = integrated[ref_start:ref_end] if ref_end > ref_start else integrated
    thr = 0.35 * np.max(seg)
    if not np.isfinite(thr) or thr <= 0:
        thr = 0.35 * np.max(integrated)
    locs = manual_findpeaks(integrated, thr, round(0.25 * fs))

    # Refine to the true R-peak in the enhanced (DWT-cleaned) signal itself, as in the paper
    # (Section 4.3); the causal Pan-Tompkins filters delay the band-passed signal.
    sw = round(0.075 * fs)
    base = x - np.median(x)
    r = [max(0, l - sw) + int(np.argmax(np.abs(base[max(0, l - sw):min(N, l + sw + 1)])))
         for l in locs]
    return np.unique(np.array(r, dtype=int))


def main():
    print("===== STAGE 3: HEARTBEAT SEGMENTATION (PAN-TOMPKINS) =====")
    data = load_stage2()
    sigs, fs_all = data["signals"], data["fs"]
    n = len(sigs)
    t0 = time.time()

    peaks_all, rr_all, n_beats = [], [], np.zeros(n, dtype=np.int64)
    fail = 0
    for i in tqdm(range(n), desc="R-peak detection"):
        fs = float(fs_all[i])
        x = sigs[i, DETECT_LEAD - 1].astype(float)
        try:
            r = pan_tompkins_detector(x, fs)
            if len(r) > 1:
                r = r[np.concatenate(([True], np.diff(r) >= round(MIN_RR_SEC * fs)))]
            rr = np.diff(r) / fs if len(r) > 1 else np.array([])
            pre, post = round(PRE_SEC * fs), round(POST_SEC * fs)
            valid = r[(r - pre >= 0) & (r + post < len(x))]
        except Exception as e:  # keep going, record as empty
            fail += 1
            print(f"  [warning] record {i}: {e}")
            valid, rr = np.array([], dtype=int), np.array([])
        peaks_all.append(valid)
        rr_all.append(np.round(rr * 1000).astype(np.int64))   # store RR in ms
        n_beats[i] = len(valid)

    pk_flat, pk_off = pack_ragged(peaks_all)
    rr_flat, rr_off = pack_ragged(rr_all)
    out = stage_dir(3)
    np.savez(os.path.join(out, "ECG_Stage3_Output.npz"), r_peaks=pk_flat, r_offsets=pk_off,
             rr_ms=rr_flat, rr_offsets=rr_off, n_beats=n_beats, fs=fs_all,
             detect_lead=np.full(n, DETECT_LEAD),
             beat_pre_samp=np.round(PRE_SEC * fs_all).astype(int),
             beat_post_samp=np.round(POST_SEC * fs_all).astype(int))

    hr = 60000.0 / np.concatenate([r for r in rr_all if len(r)]) if any(len(r) for r in rr_all) else np.array([])
    hr = hr[np.isfinite(hr) & (hr > 0)]
    summary = {"records": n, "failed": fail, "total_beats": int(n_beats.sum()),
               "mean_beats_per_record": float(n_beats.mean()),
               "mean_hr_bpm": float(hr.mean()) if hr.size else None,
               "median_hr_bpm": float(np.median(hr)) if hr.size else None,
               "implausible_hr_percent": float(100 * np.mean((hr < 30) | (hr > 220))) if hr.size else None,
               "seconds": round(time.time() - t0, 1)}
    save_json(summary, os.path.join(out, "summary.json"))
    print(summary)

    # ---- Fig. 3: example R-peak detection ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = int(np.argmax(n_beats > 5)) if (n_beats > 5).any() else 0
    fs = float(fs_all[i]); x = sigs[i, DETECT_LEAD - 1]; r = peaks_all[i]
    t = np.arange(len(x)) / fs
    plt.figure(figsize=(12, 4))
    plt.plot(t, x, "b", lw=0.8, label="ECG signal")
    plt.plot(t[r], x[r], "ro", ms=6, label="Detected R-peaks")
    pre, post = round(PRE_SEC * fs), round(POST_SEC * fs)
    for k in r:
        plt.axvspan((k - pre) / fs, (k + post) / fs, color="orange", alpha=0.08)
    plt.title(f"R-peak detection and beat segmentation (record {i}, lead {DETECT_LEAD}, {len(r)} beats)")
    plt.xlabel("Time (s)"); plt.ylabel("Amplitude (mV)"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir(3), "fig03_rpeak_detection.png"), dpi=200)
    plt.close()
    print(f"Stage 3 complete -> {out}")


if __name__ == "__main__":
    main()
