"""
STAGE 2: ECG SIGNAL ENHANCEMENT
Technique : Discrete Wavelet Transform (DWT) denoising (paper Eq. 3-4)
Purpose   : Remove high-frequency noise (and optionally baseline wander) while
            keeping the P-QRS-T morphology.
Method    : For every lead -> wavedec(db6, level 6) -> soft-threshold each detail
            band with the universal threshold  lambda_j = sigma_j * sqrt(2 ln N),
            sigma_j = median(|d_j|)/0.6745 -> waverec.
            With --remove_baseline the approximation at level 9 (< ~0.5 Hz at
            500 Hz) is set to zero first.
Input     : workdir/stage01/
Output    : workdir/stage02/signals.npy, meta.npz, figures/fig02_dwt_enhancement.png

(Originally implemented in MATLAB; this is the Python version.  If you still have
the MATLAB output ECG_Stage2_Output.mat you can skip Stages 1-2 entirely - see README.)
"""
import argparse
import os

import numpy as np
import pywt
from tqdm import tqdm

from ecg_pipeline.common import (stage_dir, fig_dir, load_signal_store, open_signal_store,
                                 save_meta, MAX_RECORDS)


def remove_baseline(x, wavelet="db6", level=9):
    level = min(level, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    coeffs = pywt.wavedec(x, wavelet, level=level)
    coeffs[0] = np.zeros_like(coeffs[0])
    return pywt.waverec(coeffs, wavelet)[:len(x)]


def dwt_denoise(x, wavelet="db6", level=6, mode="soft"):
    level = min(level, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    coeffs = pywt.wavedec(x, wavelet, level=level)            # [a_J, d_J, ..., d_1]
    n = len(x)
    out = [coeffs[0]]
    for d in coeffs[1:]:
        sigma = np.median(np.abs(d)) / 0.6745
        lam = sigma * np.sqrt(2 * np.log(n))
        out.append(pywt.threshold(d, lam, mode=mode))
    return pywt.waverec(out, wavelet)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wavelet", default="db6")
    ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--remove_baseline", action="store_true")
    args = ap.parse_args()

    print("===== STAGE 2: DWT SIGNAL ENHANCEMENT =====")
    data = load_signal_store(stage_dir(1), MAX_RECORDS, in_memory=False)
    raw = data.pop("signals")
    n = raw.shape[0]
    out_dir = stage_dir(2)
    store = open_signal_store(out_dir, n)

    for i in tqdm(range(n), desc="Denoising"):
        rec = np.array(raw[i], dtype=np.float64)
        for lead in range(rec.shape[0]):
            x = rec[lead]
            if args.remove_baseline:
                x = remove_baseline(x, args.wavelet)
            store[i, lead] = dwt_denoise(x, args.wavelet, args.level)
    store.flush()
    save_meta(out_dir, **data)

    # ---- Fig. 2: original vs enhanced ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = float(data["fs"][0])
    t = np.arange(raw.shape[2]) / fs
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(t, raw[0, 1], lw=0.8, color="#888888"); ax[0].set_title("Original ECG (lead II)")
    ax[1].plot(t, store[0, 1], lw=0.8, color="#1E40AF"); ax[1].set_title("DWT-enhanced ECG (lead II)")
    ax[1].set_xlabel("Time (s)")
    for a in ax:
        a.set_ylabel("Amplitude (mV)"); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir(2), "fig02_dwt_enhancement.png"), dpi=200)
    plt.close()
    print(f"Stage 2 complete -> {out_dir}")


if __name__ == "__main__":
    main()
