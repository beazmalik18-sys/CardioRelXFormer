"""
Export the exact records and the train / validation / test split used in an experiment.

Writes workdir/split_record_ids.csv with one row per record:

    index, record_id, label, split

`record_id` is the PTB-XL `ecg_id` or the Chapman-Shaoxing WFDB record name, so a reader can
rebuild the same cohort and split directly from the public PhysioNet downloads. This file
contains only identifiers and diagnostic superclass labels (no signals or patient data) and is
the file to deposit alongside the code (see README, section "Data and code availability").

Run after Stage 2 (or with ECG_STAGE2_FILE set) and after the split has been created
(Stage 6 or Stage 8 creates workdir/split.npz):

    python export_split.py
"""
import os

import numpy as np
import pandas as pd

from ecg_pipeline.common import WORKDIR, SEED, load_stage2
from ecg_pipeline.data import get_split


def main():
    meta = load_stage2(in_memory=False)
    labels = np.asarray([str(l) for l in meta["labels"]])
    rids = meta.get("record_ids")
    if rids is None:
        rids = np.arange(len(labels)).astype(str)
    classes, y, tr, va, te = get_split(labels)

    split = np.full(len(labels), "", dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    df = pd.DataFrame({"index": np.arange(len(labels)), "record_id": [str(r) for r in rids],
                       "label": labels, "split": split})
    out = os.path.join(WORKDIR, "split_record_ids.csv")
    df.to_csv(out, index=False)

    print(f"Seed {SEED}; {len(df)} records -> {out}")
    print(pd.crosstab(df["label"], df["split"], margins=True).to_string())


if __name__ == "__main__":
    main()
