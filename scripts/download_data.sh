#!/usr/bin/env bash
# Download the two public ECG databases used in the paper from PhysioNet.
#
#   PTB-XL v1.0.3            https://doi.org/10.13026/kfzx-aw45   (CC BY 4.0)
#   Chapman-Shaoxing v1.0.0  https://doi.org/10.13026/wgex-er52   (CC BY 4.0)
#
# Usage:  bash scripts/download_data.sh [target_folder] [ptbxl|chapman|all]
# Default target folder: ./data
set -euo pipefail

TARGET="${1:-./data}"
WHICH="${2:-all}"
mkdir -p "$TARGET"
cd "$TARGET"

if [[ "$WHICH" == "ptbxl" || "$WHICH" == "all" ]]; then
  echo "Downloading PTB-XL 1.0.3 (about 3 GB) ..."
  wget -r -N -c -np -nH --cut-dirs=2 -P ptb-xl-1.0.3 https://physionet.org/files/ptb-xl/1.0.3/
fi

if [[ "$WHICH" == "chapman" || "$WHICH" == "all" ]]; then
  echo "Downloading Chapman-Shaoxing / Ningbo 12-lead database 1.0.0 (about 2 GB) ..."
  wget -r -N -c -np -nH --cut-dirs=2 -P ecg-arrhythmia-1.0.0 https://physionet.org/files/ecg-arrhythmia/1.0.0/
fi

echo
echo "Done. Point --data_dir at the folder that contains ptbxl_database.csv (PTB-XL)"
echo "or the folder that contains WFDBRecords/ (Chapman-Shaoxing):"
find "$(pwd)" -maxdepth 3 \( -name ptbxl_database.csv -o -name WFDBRecords \) 2>/dev/null || true
