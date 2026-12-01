"""
STAGE 4: BEAT-LEVEL VARIATIONAL MODE DECOMPOSITION (paper Section 4.4, Eq. 7-8)

As in the paper, VMD is applied to every segmented heartbeat H_i (not to the whole record),
so the modes describe single-beat morphology and are not affected by slow rhythm changes.
Each beat window [R - 0.25 s, R + 0.40 s] of the detection lead (lead II) from Stage 3 is split
into K = 5 band-limited intrinsic mode functions (IMFs) with sum_k u_k = H_i (Eq. 8).

Input  : Stage 2 signals + Stage 3 R-peaks / beat windows
Output : workdir/stage04/beat_modes.npy    (total_beats, K, beat_len) float32  - IMFs of every beat
         workdir/stage04/beat_signals.npy  (total_beats, beat_len)    float32  - the beats H_i
         workdir/stage04/beat_index.npz    record index, R-peak position and RR interval of each
                                           beat, per-record offsets into the beat arrays
         workdir/stage04/vmd_modes.npy     (N, K, 5000) float32 - the beat IMFs placed back on the
                                           record time axis (overlaps averaged, zero between
                                           beats); used as the 5 VMD input channels of the
                                           classifier (Stage 8) and the ablation study
         workdir/stage04/vmd_meta.npz      centre frequencies / mode energies (mean over beats),
                                           valid mask
         workdir/stage04/figures/fig04a_vmd_imfs.png, fig04b_vmd_reconstruction.png
"""
import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from ecg_pipeline.common import stage_dir, fig_dir, load_stage2, unpack_ragged, TARGET_LEN

VMD_ALPHA = 2000   # bandwidth constraint
VMD_TAU = 0.0      # noise tolerance (0 = strict fidelity)
VMD_K = 5          # number of modes
VMD_DC = 0
VMD_INIT = 1       # uniform initialisation of centre frequencies
VMD_TOL = 1e-7


def run_vmd(x):
    """VMD of one heartbeat -> modes (K, len), centre frequencies (K,), mode energies (K,)."""
    from vmdpy import VMD
    x = np.nan_to_num(np.asarray(x, dtype=float))
    u, _, omega = VMD(x, VMD_ALPHA, VMD_TAU, VMD_K, VMD_DC, VMD_INIT, VMD_TOL)
    modes = np.zeros((VMD_K, len(x)), dtype=np.float32)
    modes[:, :u.shape[1]] = u                # vmdpy drops 1 sample for odd lengths
    if u.shape[1] < len(x):                  # keep sum_k u_k = H_i on the last sample
        modes[-1, u.shape[1]:] = x[u.shape[1]:]
    cf = omega[-1] if omega.ndim == 2 else omega
    return modes, np.asarray(cf, dtype=np.float32), (modes ** 2).sum(axis=1)


def decompose_record(i, x, r_peaks, pre, post):
    """VMD of every beat of one record."""
    try:
        beats = np.stack([x[r - pre:r + post] for r in r_peaks]).astype(np.float32)
        res = [run_vmd(b) for b in beats]
        modes = np.stack([m for m, _, _ in res])
        cf = np.stack([c for _, c, _ in res])
        en = np.stack([e for _, _, e in res])
        return i, beats, modes, cf, en, None
    except Exception as e:
        return i, None, None, None, None, str(e)


def to_timeline(modes, r_peaks, pre, post, length=TARGET_LEN):
    """Place the beat IMFs back on the record time axis; overlapping beats are averaged."""
    acc = np.zeros((VMD_K, length), dtype=np.float32)
    cnt = np.zeros(length, dtype=np.float32)
    for m, r in zip(modes, r_peaks):
        a, b = r - pre, min(length, r + post)
        acc[:, a:b] += m[:, :b - a]
        cnt[a:b] += 1
    return acc / np.maximum(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    print("===== STAGE 4: BEAT-LEVEL VMD =====")
    data = load_stage2()
    st3 = np.load(os.path.join(stage_dir(3), "ECG_Stage3_Output.npz"))
    peaks = unpack_ragged(st3["r_peaks"], st3["r_offsets"])
    lead = st3["detect_lead"] - 1
    pre_all, post_all = st3["beat_pre_samp"], st3["beat_post_samp"]
    sigs, fs = data["signals"], data["fs"]
    n = len(sigs)
    if len(set(pre_all + post_all)) > 1:
        raise ValueError("all records must have the same sampling rate (500 Hz) for beat-level VMD")
    pre, post = int(pre_all[0]), int(post_all[0])
    beat_len = pre + post
    n_beats = np.array([len(p) for p in peaks])
    total = int(n_beats.sum())
    offsets = np.concatenate([[0], np.cumsum(n_beats)]).astype(np.int64)
    print(f"{n} records, {total} beats of {beat_len} samples ({beat_len / fs[0]:.2f} s)")

    out = stage_dir(4)
    beat_modes = np.lib.format.open_memmap(os.path.join(out, "beat_modes.npy"), mode="w+",
                                           dtype=np.float32, shape=(total, VMD_K, beat_len))
    beat_sigs = np.lib.format.open_memmap(os.path.join(out, "beat_signals.npy"), mode="w+",
                                          dtype=np.float32, shape=(total, beat_len))
    rec_modes = np.lib.format.open_memmap(os.path.join(out, "vmd_modes.npy"), mode="w+",
                                          dtype=np.float32, shape=(n, VMD_K, TARGET_LEN))
    beat_cf = np.zeros((total, VMD_K), dtype=np.float32)
    cfreq = np.full((n, VMD_K), np.nan, dtype=np.float32)
    energy = np.full((n, VMD_K), np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    t0 = time.time()
    for s in range(0, n, args.chunk):
        idx = [i for i in range(s, min(n, s + args.chunk)) if n_beats[i] > 0]
        res = Parallel(n_jobs=args.n_jobs)(
            delayed(decompose_record)(i, np.asarray(sigs[i, lead[i], :TARGET_LEN]), peaks[i], pre, post)
            for i in idx)
        for i, beats, modes, cf, en, err in res:
            if err:
                print(f"  [warning] record {i} failed VMD: {err}")
                continue
            a, b = offsets[i], offsets[i + 1]
            beat_sigs[a:b], beat_modes[a:b], beat_cf[a:b] = beats, modes, cf
            rec_modes[i] = to_timeline(modes, peaks[i], pre, post)
            cfreq[i], energy[i] = cf.mean(0), en.mean(0)
            valid[i] = True
        print(f"   {min(n, s + args.chunk)}/{n} records ({time.time() - t0:.0f} s)")
    for m in (beat_modes, beat_sigs, rec_modes):
        m.flush()

    # RR interval of each beat (to the previous R-peak; first beat uses the next one)
    beat_rec = np.repeat(np.arange(n), n_beats)
    beat_r = np.concatenate([p for p in peaks if len(p)]) if total else np.array([], int)
    beat_rr = np.full(total, np.nan, dtype=np.float32)
    for i in range(n):
        p = peaks[i]
        if len(p) > 1:
            d = np.diff(p) / fs[i] * 1000.0
            beat_rr[offsets[i]:offsets[i + 1]] = np.concatenate([[d[0]], d])
    np.savez(os.path.join(out, "beat_index.npz"), offsets=offsets, record=beat_rec, r_peak=beat_r,
             rr_ms=beat_rr, center_freqs=beat_cf, pre=pre, post=post, fs=fs)
    np.savez(os.path.join(out, "vmd_meta.npz"), center_freqs=cfreq, mode_energy=energy,
             valid=valid, n_beats=n_beats, detect_lead=lead + 1, fs=fs)
    print(f"VMD done: {valid.sum()}/{n} records, {total} beats ({time.time() - t0:.0f} s)")

    # ---- Fig. 4: one beat with its IMFs and the reconstruction (Eq. 8) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = int(np.argmax(valid))
    j = int(offsets[i])
    h, m = np.array(beat_sigs[j]), np.array(beat_modes[j])
    t = (np.arange(beat_len) - pre) / fs[i] * 1000.0
    fig, axes = plt.subplots(VMD_K + 1, 1, figsize=(10, 10), sharex=True)
    for k in range(VMD_K):
        axes[k].plot(t, m[k], lw=1.0)
        axes[k].set_title(f"IMF {k + 1}  (centre frequency {beat_cf[j, k] * fs[i]:.1f} Hz)")
        axes[k].grid(alpha=0.3)
    axes[-1].plot(t, m.sum(0), "r", lw=1.0); axes[-1].set_title("Reconstructed beat (sum of IMFs)")
    axes[-1].set_xlabel("Time relative to R-peak (ms)"); axes[-1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(4), "fig04a_vmd_imfs.png"), dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, h, "b", lw=1.2, label="Segmented heartbeat $H_i$")
    ax.plot(t, m.sum(0), "r--", lw=1.0, label=r"$\sum_k u_k$")
    ax.set_xlabel("Time relative to R-peak (ms)"); ax.set_ylabel("Amplitude (mV)")
    ax.set_title(f"Beat-level VMD reconstruction (record {i}, beat 1)"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(4), "fig04b_vmd_reconstruction.png"), dpi=200); plt.close()
    print(f"Stage 4 complete -> {out}")


if __name__ == "__main__":
    main()
