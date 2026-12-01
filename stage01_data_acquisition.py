"""
STAGE 1: ECG DATA ACQUISITION (paper Section 3.1)
Reads the raw 12-lead recordings (500 Hz, 10 s) and gives every record one of the five
diagnostic superclasses: NORM, MI, STTC, CD, HYP.

Datasets
  --dataset ptbxl    PTB-XL v1.0.3            https://physionet.org/content/ptb-xl/1.0.3/
                     labels: SCP codes -> diagnostic superclass (scp_statements.csv)
  --dataset chapman  Chapman-Shaoxing 12-lead  https://physionet.org/content/ecg-arrhythmia/1.0.0/
                     labels: SNOMED-CT codes in the header (#Dx) -> superclass (CHAPMAN_SNOMED below)

Output  : workdir/stage01/signals.npy  (N, 12, 5000) float32, raw ECG in mV
          workdir/stage01/meta.npz     labels, fs, record_ids, patient_ids
          workdir/stage01/class_distribution.csv

Usage:
    python stage01_data_acquisition.py --dataset ptbxl   --data_dir /path/ptb-xl-1.0.3
    python stage01_data_acquisition.py --dataset chapman --data_dir /path/ecg-arrhythmia-1.0.0
Use a separate ECG_WORKDIR for each dataset.
"""
import argparse
import ast
import glob
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from ecg_pipeline.common import stage_dir, open_signal_store, save_meta, SUPERCLASSES, TARGET_LEN, SEED

# SNOMED-CT code -> diagnostic superclass (Chapman-Shaoxing). Edit here to change the mapping.
SINUS_RHYTHM = "426783006"
CHAPMAN_SNOMED = {
    # MI - myocardial infarction / ischaemia
    "164865005": "MI", "57054005": "MI", "54329005": "MI", "413444003": "MI",
    "426434006": "MI", "425419005": "MI", "425623009": "MI",
    # STTC - ST/T changes
    "164934002": "STTC", "59931005": "STTC", "429622005": "STTC", "164931005": "STTC",
    "55930002": "STTC", "428750005": "STTC", "164930006": "STTC",
    # CD - conduction disturbance
    "270492004": "CD", "195042002": "CD", "27885002": "CD", "164909002": "CD",
    "59118001": "CD", "713427006": "CD", "713426002": "CD", "445118002": "CD",
    "445211001": "CD", "698252002": "CD", "251120003": "CD", "74390002": "CD",
    # HYP - hypertrophy / enlargement
    "164873001": "HYP", "89792004": "HYP", "446358003": "HYP", "67741000119109": "HYP",
    "446813000": "HYP",
}
# when several superclasses are present and --label_mode primary: rarest first
PRIORITY = ["MI", "HYP", "CD", "STTC", "NORM"]


def pick_label(classes, label_mode):
    if not classes:
        return None
    if len(classes) == 1:
        return next(iter(classes))
    if label_mode == "single":
        return None
    return next(c for c in PRIORITY if c in classes)


# ---------------------------------------------------------------- PTB-XL
def ptbxl_records(data_dir, label_mode):
    db = pd.read_csv(os.path.join(data_dir, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(data_dir, "scp_statements.csv"), index_col=0)
    code_to_class = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()
    rows = []
    for ecg_id, r in db.iterrows():
        codes = ast.literal_eval(r["scp_codes"]) if isinstance(r["scp_codes"], str) else r["scp_codes"]
        votes = {}
        for code, lik in codes.items():
            c = code_to_class.get(code)
            if c in SUPERCLASSES:
                votes[c] = votes.get(c, 0.0) + float(lik)
        if not votes:
            continue
        if len(votes) == 1:
            lab = next(iter(votes))
        elif label_mode == "single":
            continue
        else:  # primary: highest summed likelihood
            lab = max(votes, key=votes.get)
        rows.append({"record_id": str(ecg_id), "patient_id": str(int(r["patient_id"])), "label": lab,
                     "path": os.path.join(data_dir, r["filename_hr"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Chapman-Shaoxing
def chapman_records(data_dir, label_mode):
    import wfdb
    heads = sorted(glob.glob(os.path.join(data_dir, "**", "*.hea"), recursive=True))
    if not heads:
        raise FileNotFoundError(f"No .hea files under {data_dir}")
    rows = []
    for h in tqdm(heads, desc="Reading headers"):
        rec = h[:-4]
        try:
            hdr = wfdb.rdheader(rec)
        except Exception:
            continue
        dx = []
        for c in hdr.comments or []:
            if c.strip().lower().startswith("dx"):
                dx = [x.strip() for x in c.split(":", 1)[1].split(",") if x.strip()]
        classes = {CHAPMAN_SNOMED[d] for d in dx if d in CHAPMAN_SNOMED}
        if not classes and set(dx) == {SINUS_RHYTHM}:
            classes = {"NORM"}
        lab = pick_label(classes, label_mode)
        if lab:
            rows.append({"record_id": os.path.basename(rec), "patient_id": os.path.basename(rec),
                         "label": lab, "path": rec})
    return pd.DataFrame(rows)


def read_signal(path):
    """Return (12, L) float32 in mV and fs. Handles WFDB .dat and Challenge-style .mat records."""
    import wfdb
    if os.path.exists(path + ".mat") and not os.path.exists(path + ".dat"):
        from scipy.io import loadmat
        hdr = wfdb.rdheader(path)
        val = np.asarray(loadmat(path + ".mat")["val"], dtype=np.float32)
        gain = np.array(hdr.adc_gain, dtype=np.float32)[:, None]
        base = np.array(hdr.baseline or [0] * len(gain), dtype=np.float32)[:, None]
        return (val - base) / gain, float(hdr.fs)
    sig, fields = wfdb.rdsamp(path)
    return sig.T.astype(np.float32), float(fields["fs"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ptbxl", "chapman"], default="ptbxl")
    ap.add_argument("--data_dir", "--ptbxl_dir", dest="data_dir", required=True)
    ap.add_argument("--label_mode", choices=["single", "primary"], default="single",
                    help="single: keep records with exactly one superclass (default); "
                         "primary: keep all, choose one superclass per record")
    ap.add_argument("--max_records", type=int, default=0, help="0 = all eligible records (stratified subsample)")
    args = ap.parse_args()

    print(f"===== STAGE 1: ECG DATA ACQUISITION ({args.dataset}) =====")
    db = (ptbxl_records if args.dataset == "ptbxl" else chapman_records)(args.data_dir, args.label_mode)
    if args.max_records and args.max_records < len(db):
        frac = args.max_records / len(db)
        db = db.groupby("label", group_keys=False).apply(
            lambda g: g.sample(max(1, round(len(g) * frac)), random_state=SEED))
    db = db.reset_index(drop=True)
    n = len(db)
    print(f"{n} records selected (label_mode={args.label_mode})")

    out = stage_dir(1)
    store = open_signal_store(out, n)
    fs_list, ok = [], np.ones(n, dtype=bool)
    for i, r in tqdm(db.iterrows(), total=n, desc="Reading signals"):
        try:
            sig, fs = read_signal(r["path"])
        except Exception as e:
            print(f"  [warning] {r['record_id']}: {e}")
            ok[i] = False; fs_list.append(500.0); continue
        sig = np.nan_to_num(sig)
        if fs != 500:                                   # resample to 500 Hz if needed
            from scipy.signal import resample
            sig = resample(sig, int(round(sig.shape[1] * 500 / fs)), axis=1).astype(np.float32); fs = 500.0
        L = min(sig.shape[1], TARGET_LEN)
        store[i, :, :L] = sig[:12, :L]
        fs_list.append(fs)
    store.flush()
    if not ok.all():
        print(f"{(~ok).sum()} unreadable records kept as zeros - consider removing them")

    save_meta(out, labels=db["label"].values, fs=np.array(fs_list), record_ids=db["record_id"].values,
              patient_ids=db["patient_id"].values)
    dist = db["label"].value_counts().rename_axis("class").reset_index(name="count")
    dist["percent"] = (100 * dist["count"] / n).round(2)
    dist.to_csv(os.path.join(out, "class_distribution.csv"), index=False)
    print(dist.to_string(index=False))
    print(f"Stage 1 complete -> {out}")


if __name__ == "__main__":
    main()
