"""
STAGE 4: SIGNAL DECOMPOSITION
Technique : Variational Mode Decomposition (VMD), K = 5 modes (paper Eq. 7-8)
Purpose   : Split the ECG (detection lead, full 10 s record) into band-limited
            intrinsic mode functions (IMFs).
Input     : Stage 2 signals + Stage 3 metadata
Output    : workdir/stage04/vmd_modes.npy   (N, K, 5000) float32
            workdir/stage04/vmd_meta.npz     center frequencies, mode energy, valid mask
            workdir/stage04/figures/fig04a_vmd_imfs.png, fig04b_vmd_reconstruction.png

Note: VMD is the slowest stage (~0.5-2 s per record). Use --n_jobs to run in parallel.
"""
import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from ecg_pipeline.common import stage_dir, fig_dir, load_stage2, TARGET_LEN

VMD_ALPHA = 2000   # bandwidth constraint
VMD_TAU = 0.0      # noise tolerance (0 = strict fidelity)
VMD_K = 5          # number of modes
VMD_DC = 0
VMD_INIT = 1       # uniform initialisation of centre frequencies
VMD_TOL = 1e-7


def run_vmd(x):
    from vmdpy import VMD
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if len(x) < 32:
        raise ValueError("signal too short for VMD")
    u, _, omega = VMD(x, VMD_ALPHA, VMD_TAU, VMD_K, VMD_DC, VMD_INIT, VMD_TOL)
    modes = np.zeros((VMD_K, len(x)), dtype=np.float32)
    modes[:, :u.shape[1]] = u                # vmdpy drops 1 sample for odd lengths
    cf = omega[-1] if omega.ndim == 2 else omega
    return modes, np.asarray(cf, dtype=np.float32), (modes ** 2).sum(axis=1)


def _safe(i, x):
    try:
        return i, run_vmd(x), None
    except Exception as e:
        return i, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    print("===== STAGE 4: SIGNAL DECOMPOSITION (VMD) =====")
    data = load_stage2()
    st3 = np.load(os.path.join(stage_dir(3), "ECG_Stage3_Output.npz"))
    lead = st3["detect_lead"] - 1
    sigs = data["signals"]
    n = len(sigs)

    out = stage_dir(4)
    modes_mm = np.lib.format.open_memmap(os.path.join(out, "vmd_modes.npy"), mode="w+",
                                         dtype=np.float32, shape=(n, VMD_K, TARGET_LEN))
    cfreq = np.zeros((n, VMD_K), dtype=np.float32)
    energy = np.zeros((n, VMD_K), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    t0 = time.time()
    for s in range(0, n, args.chunk):
        idx = range(s, min(n, s + args.chunk))
        res = Parallel(n_jobs=args.n_jobs)(delayed(_safe)(i, sigs[i, lead[i], :TARGET_LEN]) for i in idx)
        for i, r, err in res:
            if err:
                print(f"  [warning] record {i} failed VMD: {err}")
                continue
            modes_mm[i], cfreq[i], energy[i] = r
            valid[i] = True
        done = min(n, s + args.chunk)
        print(f"   {done}/{n} records ({time.time() - t0:.0f} s)")
    modes_mm.flush()
    np.savez(os.path.join(out, "vmd_meta.npz"), center_freqs=cfreq, mode_energy=energy,
             valid=valid, detect_lead=lead + 1, fs=data["fs"])
    print(f"VMD done: {valid.sum()}/{n} records OK")

    # ---- Fig. 4: IMFs and reconstruction for record 0 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = int(np.argmax(valid))
    m = np.array(modes_mm[i]); x = sigs[i, lead[i], :TARGET_LEN]
    fig, axes = plt.subplots(VMD_K + 1, 1, figsize=(14, 10), sharex=True)
    for k in range(VMD_K):
        axes[k].plot(m[k], lw=0.8); axes[k].set_title(f"IMF {k + 1}"); axes[k].grid(alpha=0.3)
    axes[-1].plot(m.sum(0), "r", lw=0.8); axes[-1].set_title("Reconstructed signal"); axes[-1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(4), "fig04a_vmd_imfs.png"), dpi=200); plt.close()

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    axes[0].plot(x, lw=0.8); axes[0].set_title("Original ECG signal")
    axes[1].plot(m.sum(0), "r", lw=0.8); axes[1].set_title("Reconstructed signal from VMD")
    for a in axes: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(4), "fig04b_vmd_reconstruction.png"), dpi=200); plt.close()
    print(f"Stage 4 complete -> {out}")


if __name__ == "__main__":
    main()
