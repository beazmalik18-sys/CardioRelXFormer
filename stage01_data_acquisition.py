"""
STAGE 1: ECG DATA ACQUISITION
Dataset : PTB-XL (12-lead, 500 Hz, 10 s) - https://physionet.org/content/ptb-xl/1.0.3/
Purpose : Read the raw 12-lead recordings and give every record one of the five
          diagnostic superclasses: NORM, MI, STTC, CD, HYP.
Output  : workdir/stage01/signals.npy  (N, 12, 5000) float32, raw ECG in mV
          workdir/stage01/meta.npz     labels, fs, record_ids, patient_ids
          workdir/stage01/class_distribution.csv

(Originally implemented in MATLAB; this is the Python version.)

Usage:
    python stage01_data_acquisition.py --ptbxl_dir /path/to/ptb-xl-1.0.3
    python stage01_data_acquisition.py --ptbxl_dir ... --label_mode primary --max_records 5000
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from ecg_pipeline.common import (stage_dir, open_signal_store, save_meta, SUPERCLASSES,
                                 TARGET_LEN, SEED)


def superclass_labels(db, scp, label_mode):
    """Map each record's SCP codes to one diagnostic superclass."""
    diag = scp[scp["diagnostic"] == 1]
    code_to_class = diag["diagnostic_class"].to_dict()

    labels = []
    for codes in db["scp_codes"]:
        codes = ast.literal_eval(codes) if isinstance(codes, str) else codes
        # likelihood-weighted vote per superclass
        votes = {}
        for code, likelihood in codes.items():
            cls = code_to_class.get(code)
            if cls in SUPERCLASSES:
                votes[cls] = votes.get(cls, 0.0) + float(likelihood)
        if not votes:
            labels.append(None)
        elif label_mode == "single":
            labels.append(next(iter(votes)) if len(votes) == 1 else None)
        else:  # "primary": superclass with the highest summed likelihood
            labels.append(max(votes, key=votes.get))
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl_dir", required=True, help="folder containing ptbxl_database.csv")
    ap.add_argument("--label_mode", choices=["single", "primary"], default="single",
                    help="single: keep only records with exactly one superclass (default); "
                         "primary: keep every record, label = most likely superclass")
    ap.add_argument("--max_records", type=int, default=0, help="0 = all eligible records")
    args = ap.parse_args()

    import wfdb

    print("===== STAGE 1: ECG DATA ACQUISITION (PTB-XL) =====")
    db = pd.read_csv(os.path.join(args.ptbxl_dir, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(args.ptbxl_dir, "scp_statements.csv"), index_col=0)
    db["label"] = superclass_labels(db, scp, args.label_mode)
    db = db[db["label"].notna()]
    if args.max_records and args.max_records < len(db):
        # stratified subsample so every class keeps its share
        db = (db.groupby("label", group_keys=False)
                .apply(lambda g: g.sample(max(1, round(len(g) * args.max_records / len(db))),
                                          random_state=SEED)))
    db = db.sort_index()
    n = len(db)
    print(f"{n} records selected (label_mode={args.label_mode})")

    out = stage_dir(1)
    store = open_signal_store(out, n)
    fs_list = []
    for i, (ecg_id, row) in enumerate(tqdm(db.iterrows(), total=n, desc="Reading records")):
        sig, fields = wfdb.rdsamp(os.path.join(args.ptbxl_dir, row["filename_hr"]))  # 500 Hz
        sig = np.nan_to_num(sig.T.astype(np.float32))                                 # (12, L)
        L = min(sig.shape[1], TARGET_LEN)
        store[i, :, :L] = sig[:12, :L]
        fs_list.append(float(fields["fs"]))
    store.flush()

    save_meta(out, labels=db["label"].values.astype(str), fs=np.array(fs_list),
              record_ids=db.index.values.astype(str),
              patient_ids=db["patient_id"].values.astype(np.int64).astype(str))

    dist = db["label"].value_counts().rename_axis("class").reset_index(name="count")
    dist["percent"] = (100 * dist["count"] / n).round(2)
    dist.to_csv(os.path.join(out, "class_distribution.csv"), index=False)
    print(dist.to_string(index=False))
    print(f"Stage 1 complete -> {out}")


if __name__ == "__main__":
    main()
