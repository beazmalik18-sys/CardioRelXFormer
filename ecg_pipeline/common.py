"""
Shared helpers for the CardioRelXFormer pipeline.

All stages read and write inside one working folder, set with the
ECG_WORKDIR environment variable (default: ./workdir). Each stage writes to
its own sub-folder: workdir/stage01, workdir/stage02, ... workdir/stage11.
"""
import os
import json
import random

import numpy as np

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
WORKDIR = os.path.abspath(os.environ.get("ECG_WORKDIR", "./workdir"))
SEED = int(os.environ.get("ECG_SEED", "42"))
MAX_RECORDS = int(os.environ.get("ECG_MAX_RECORDS", "0"))  # 0 = use all records

LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
              'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
SUPERCLASSES = ['CD', 'HYP', 'MI', 'NORM', 'STTC']
CLASS_DISPLAY = {
    'NORM': 'Normal',
    'MI': 'Myocardial Infarction',
    'STTC': 'ST/T Change',
    'CD': 'Conduction Disturbance',
    'HYP': 'Hypertrophy',
}
TARGET_LEN = 5000  # 10 s at 500 Hz


def stage_dir(n):
    """Return (and create) the output folder of stage n."""
    d = os.path.join(WORKDIR, f"stage{n:02d}")
    os.makedirs(d, exist_ok=True)
    return d


def fig_dir(n):
    d = os.path.join(stage_dir(n), "figures")
    os.makedirs(d, exist_ok=True)
    return d


def stage2_path():
    """Stage 2 output folder. Set ECG_STAGE2_FILE to use the original MATLAB .mat file."""
    return os.environ.get("ECG_STAGE2_FILE", stage_dir(2))


# ----------------------------------------------------------------------------
# Signal datasets on disk: <folder>/signals.npy (N,12,5000 float32, memory-mapped)
#                         <folder>/meta.npz    (labels, fs, record_ids, patient_ids)
# ----------------------------------------------------------------------------
def open_signal_store(folder, n, length=TARGET_LEN):
    os.makedirs(folder, exist_ok=True)
    return np.lib.format.open_memmap(os.path.join(folder, "signals.npy"), mode="w+",
                                     dtype=np.float32, shape=(n, 12, length))


def save_meta(folder, **arrays):
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype == object or a.dtype.kind in "OT":       # pandas strings -> fixed unicode
            a = np.array([str(x) for x in a], dtype=str)
        clean[k] = a
    np.savez(os.path.join(folder, "meta.npz"), **clean)


def load_signal_store(folder, max_records=0, in_memory=True):
    sig = np.load(os.path.join(folder, "signals.npy"), mmap_mode="r")
    meta = np.load(os.path.join(folder, "meta.npz"), allow_pickle=False)
    out = {k: meta[k] for k in meta.files}
    n = len(sig) if not max_records else min(max_records, len(sig))
    out = {k: v[:n] for k, v in out.items()}
    out["signals"] = np.array(sig[:n]) if in_memory else sig[:n]
    return out


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Ragged arrays (lists of variable-length int arrays) without pickle
# ----------------------------------------------------------------------------
def pack_ragged(list_of_arrays):
    lengths = np.array([len(a) for a in list_of_arrays], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat = (np.concatenate(list_of_arrays).astype(np.int64)
            if lengths.sum() > 0 else np.zeros(0, dtype=np.int64))
    return flat, offsets


def unpack_ragged(flat, offsets):
    return [flat[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


# ----------------------------------------------------------------------------
# Stage 2 loader: supports the Python .npz output AND the original MATLAB file
# ----------------------------------------------------------------------------
def _fit_length(sig, length=TARGET_LEN):
    """Crop or zero-pad a (leads, samples) array to a fixed number of samples."""
    if sig.shape[1] >= length:
        return sig[:, :length]
    out = np.zeros((sig.shape[0], length), dtype=sig.dtype)
    out[:, :sig.shape[1]] = sig
    return out


def _mat_value(f, ref):
    """Decode a MATLAB v7.3 cell: char arrays -> str, numbers -> str of first value."""
    arr = np.array(f[ref][()])
    flat = arr.flatten()
    if arr.dtype.kind == 'u' and arr.dtype.itemsize == 2:      # MATLAB char
        return ''.join(chr(int(c)) for c in flat)
    if flat.size == 0:
        return ''
    v = flat[0]
    return str(int(v)) if float(v).is_integer() else str(v)


def load_stage2(path=None, max_records=MAX_RECORDS, in_memory=True):
    """
    Returns a dict with:
      signals    float32 (N, 12, 5000)  enhanced ECG, leads x samples
      labels     str     (N,)           superclass label (CD/HYP/MI/NORM/STTC)
      fs         float   (N,)           sampling frequency (Hz)
      record_ids str     (N,)
    `path` is either the Stage 2 folder (Python pipeline) or a MATLAB .mat file.
    """
    path = path or stage2_path()
    if os.path.isdir(path):
        if not os.path.exists(os.path.join(path, "signals.npy")):
            raise FileNotFoundError(
                f"No Stage 2 output in {path}.\nRun stage01 and stage02 first, or set "
                "ECG_STAGE2_FILE to your MATLAB ECG_Stage2_Output.mat file.")
        return load_signal_store(path, max_records, in_memory)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Stage 2 file not found: {path}")

    # ---- MATLAB v7.3 (HDF5) struct array named ECG_DB ----
    import h5py
    with h5py.File(path, "r") as f:
        g = f["ECG_DB"]
        n = g["signal"].shape[0]
        if max_records:
            n = min(n, max_records)

        def ref(field, i):
            ds = g[field]
            return ds[i, 0] if ds.ndim == 2 else ds[i]

        signals = np.zeros((n, 12, TARGET_LEN), dtype=np.float32)
        labels, fs, rids = [], [], []
        for i in range(n):
            s = np.array(f[ref("signal", i)][()], dtype=np.float32)
            if s.ndim == 1:
                s = s[None, :]
            if s.shape[0] > s.shape[1]:          # make it (leads, samples)
                s = s.T
            s[~np.isfinite(s)] = 0.0
            signals[i, :s.shape[0]] = _fit_length(s)[:12]
            labels.append(_mat_value(f, ref("label", i)))
            fs.append(float(_mat_value(f, ref("fs", i))) if "fs" in g else 500.0)
            rids.append(_mat_value(f, ref("record_id", i)) if "record_id" in g else str(i))
    return {"signals": signals, "labels": np.array(labels),
            "fs": np.array(fs, dtype=np.float64), "record_ids": np.array(rids)}


def zscore_records(signals):
    """Per-record z-score normalisation (in place), as used for the classifier."""
    for i in range(len(signals)):
        s = signals[i]
        signals[i] = (s - s.mean()) / (s.std() + 1e-8)
    return signals
