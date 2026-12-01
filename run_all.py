"""
Run the whole pipeline (or a range of stages) in order.

Examples
    # everything, starting from the raw PTB-XL download
    python run_all.py --ptbxl_dir /path/to/ptb-xl-1.0.3

    # start from an existing MATLAB Stage 2 file (skips Stages 1-2)
    ECG_STAGE2_FILE=/path/ECG_Stage2_Output.mat python run_all.py --from_stage 3

    # only re-run classification + evaluation
    python run_all.py --from_stage 8 --to_stage 11
"""
import argparse
import os
import subprocess
import sys
import time

STAGES = {
    1: "stage01_data_acquisition.py",
    2: "stage02_dwt_enhancement.py",
    3: "stage03_pan_tompkins.py",
    4: "stage04_vmd.py",
    5: "stage05_feature_extraction.py",
    6: "stage06_mrmr.py",
    7: "stage07_gat.py",
    8: "stage08_classifier.py",
    9: "stage09_shap.py",
    10: "stage10_prediction.py",
    11: "stage11_evaluation.py",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from_stage", type=int, default=None)
    ap.add_argument("--to_stage", type=int, default=11)
    ap.add_argument("--ptbxl_dir", help="needed for Stage 1")
    ap.add_argument("--model", default="ecgfounder", choices=["ecgfounder", "cnn_transformer"])
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()

    start = args.from_stage or (3 if os.environ.get("ECG_STAGE2_FILE") else 1)
    here = os.path.dirname(os.path.abspath(__file__))
    for s in range(start, args.to_stage + 1):
        cmd = [sys.executable, os.path.join(here, STAGES[s])]
        if s == 1:
            if not args.ptbxl_dir:
                sys.exit("Stage 1 needs --ptbxl_dir (or set ECG_STAGE2_FILE and use --from_stage 3)")
            cmd += ["--ptbxl_dir", args.ptbxl_dir]
        if s == 8:
            cmd += ["--model", args.model, "--epochs", str(args.epochs)]
        print(f"\n######## Stage {s}: {STAGES[s]} ########", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=here)
        print(f"######## Stage {s} finished in {time.time() - t0:.0f} s ########", flush=True)


if __name__ == "__main__":
    main()
