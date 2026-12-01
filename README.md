# CardioRelXFormer

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
<!-- After the first release is archived on Zenodo, replace XXXXXXX below with the record number -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

**An explainable graph attention–Transformer framework for multi-class diagnosis of cardiovascular diseases from 12-lead ECG**

Code supporting the article *"An Explainable Graph Attention-Transformer AI Framework for Automated Multi-Class Diagnosis of Cardiovascular Diseases from 12-Lead ECG"* by A. Alqahtani, B. B. Fatima, K. Alnowaiser, M. M. Altamimi, B. Alabdullah, F. Alhayan, M. Waqar and A. Jalal, submitted to *Royal Society Open Science* (manuscript RSOS-263010).

The pipeline is evaluated on **PTB-XL** and **Chapman–Shaoxing** and classifies 12-lead ECG records into five diagnostic superclasses:
**NORM** (normal), **MI** (myocardial infarction), **STTC** (ST/T change), **CD** (conduction disturbance) and **HYP** (hypertrophy).

---

## 1. Pipeline overview

```
 12-lead ECG (PTB-XL / Chapman-Shaoxing)
        │
  1 Acquisition ─▶ 2 DWT enhancement ─▶ 3 Pan-Tompkins ─▶ 4 VMD (5 IMFs) ─▶ 5 Multi-domain features
                          │                                     │                       │
                          │                                     │              6 mRMR (15 features)
                          │                                     │                       │
                          │                                     │              7 Feature graph + GAT
                          ▼                                     ▼                       ▼
                 ┌──────────────────────────────────────────────────────────────────────────┐
                 │ 8 CardioRelXFormer                                                        │
                 │   signal branch : 12 leads + 5 IMFs ─▶ CNN ─▶ morphology tokens          │
                 │   feature branch: 15 features on graph ─▶ GAT ─▶ feature tokens          │
                 │   fusion        : [CLS] + tokens ─▶ Transformer encoder ─▶ Softmax        │
                 └──────────────────────────────────────────────────────────────────────────┘
                          │
             9 SHAP (leads + features) ─▶ 10 Softmax prediction ─▶ 11 Evaluation ─▶ Ablation study
```

| Stage | Script | Paper section | What it does | Main output | Figure |
|---|---|---|---|---|---|
| 1 | `stage01_data_acquisition.py` | 4.1 | Reads PTB-XL or Chapman–Shaoxing (500 Hz, 10 s), maps diagnostic codes to one superclass per record | `stage01/signals.npy`, `meta.npz` | – |
| 2 | `stage02_dwt_enhancement.py` | 4.2 | DWT (db6, level 6) soft-threshold denoising of every lead | `stage02/signals.npy`, `meta.npz` | Fig. 2 |
| 3 | `stage03_pan_tompkins.py` | 4.3 | Pan-Tompkins R-peak detection on lead II, RR intervals, beat windows (−0.25 s / +0.40 s) | `stage03/ECG_Stage3_Output.npz` | Fig. 3 |
| 4 | `stage04_vmd.py` | 4.4 | VMD into K = 5 IMFs (α = 2000) | `stage04/vmd_modes.npy` | Fig. 4 |
| 5 | `stage05_feature_extraction.py` | 4.5 | Temporal, statistical, frequency, wavelet and nonlinear features | `stage05/ECG_Stage5_Features.csv` | Figs. 5–9 |
| 6 | `stage06_mrmr.py` | 4.6 | mRMR (mutual information) selection of 15 features on the training split | `stage06/ECG_Stage6_Selected_Features.csv` | Fig. 10 |
| 7 | `stage07_gat.py` | 4.7 | Builds the feature graph; GAT attention = feature relationships | `stage07/feature_graph_edges.npy`, `gat_attention_edges.csv` | Fig. 11 |
| 8 | `stage08_classifier.py` | 4.8 | Trains CardioRelXFormer (GAT feature branch + CNN–Transformer) | `stage08/best_model.pt` | Fig. 12 |
| 9 | `stage09_shap.py` | 4.9 | SHAP for leads, time samples and the 15 ECG features | `stage09/lead_importance.csv`, `feature_importance.csv` | Fig. 13 |
| 10 | `stage10_prediction.py` | 4.10 | Softmax probabilities, predicted class, ROC curves | `stage10/test_predictions.csv` | Fig. 14 |
| 11 | `stage11_evaluation.py` | 5.2–5.3 | Precision, recall, specificity, F1, ROC-AUC, MCC | `stage11/*_metrics.csv / .md` | Tables 1–3, 7 |
| – | `ablation_study.py` | 5.5 | CNN → +DWT → +VMD → +GAT → complete framework | `ablation/ablation_results.csv / .md` | Tables 5–6 |
| – | `export_split.py` | 5.1 | Record IDs, labels and train/val/test assignment of the cohort | `split_record_ids.csv` | – |

Shared code lives in `ecg_pipeline/` (`common.py`: paths and loading, `data.py`: split and classifier inputs, `models.py`: networks, `train.py`: training and metrics).

---

## 2. Installation

Python 3.10+ is recommended. A GPU is strongly recommended for Stage 8–9 and the ablation study.

```bash
git clone https://github.com/beazmalik18-sys/CardioRelXFormer.git
cd CardioRelXFormer
pip install -r requirements.txt
```

On Google Colab, open **`notebooks/CardioRelXFormer_Colab.ipynb`** — it installs everything and runs every stage cell by cell (see section 4).

## 3. Data

No ECG data are stored in this repository. Both databases are open access on PhysioNet under the
Creative Commons Attribution 4.0 licence and must be downloaded from there:

| Dataset | Version | DOI | Download | `--data_dir` points to |
|---|---|---|---|---|
| PTB-XL (Wagner et al. 2022) | 1.0.3 | [10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | https://physionet.org/content/ptb-xl/1.0.3/ | folder with `ptbxl_database.csv` |
| Chapman–Shaoxing 12-lead (Zheng et al. 2022) | 1.0.0 | [10.13026/wgex-er52](https://doi.org/10.13026/wgex-er52) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | folder with `WFDBRecords/` |

```bash
bash scripts/download_data.sh ./data all        # or: ptbxl / chapman
```

**Labels.** PTB-XL: SCP codes → diagnostic superclass (`scp_statements.csv`).
Chapman–Shaoxing: SNOMED-CT codes in each header (`#Dx`) → superclass using the table `CHAPMAN_SNOMED`
in `stage01_data_acquisition.py` (e.g. 164865005 → MI, 164934002 → STTC, 59118001 → CD, 164873001 → HYP;
sinus rhythm 426783006 alone → NORM). With the default `--label_mode single` only records belonging to exactly one superclass are kept.

## 4. How to run

All outputs go to one working folder chosen with the `ECG_WORKDIR` environment variable
(default `./workdir`). Each stage reads the previous stage's output from there, so stages can be
re-run individually.

**Whole pipeline, PTB-XL (with ablation study):**
```bash
export ECG_WORKDIR=/path/to/workdir_ptbxl
python run_all.py --dataset ptbxl --data_dir /path/to/ptb-xl-1.0.3 --ablation
```

**Whole pipeline, Chapman–Shaoxing** (use a separate work folder):
```bash
export ECG_WORKDIR=/path/to/workdir_chapman
python run_all.py --dataset chapman --data_dir /path/to/ecg-arrhythmia-1.0.0 --ablation
```

**Start from an existing MATLAB Stage 2 file** (`ECG_Stage2_Output.mat`, v7.3 struct array `ECG_DB`
with fields `signal`, `label`, `fs`, `record_id`). Stages 1–2 are skipped and this file is used
directly:
```bash
export ECG_WORKDIR=/path/to/workdir
export ECG_STAGE2_FILE=/path/to/ECG_Stage2_Output.mat
python run_all.py --from_stage 3
```

**Single stages:**
```bash
python stage08_classifier.py                              # CardioRelXFormer, 30 epochs
python stage08_classifier.py --model cnn_transformer      # baseline: signal-only CNN-Transformer
python stage08_classifier.py --model ecgfounder           # baseline: fine-tuned ECGFounder
python ablation_study.py --epochs 30
python run_all.py --from_stage 8 --to_stage 11
```

**Quick test on a small subset:** `export ECG_MAX_RECORDS=200` (any stage that loads Stage 2 data uses only the first 200 records).

### Settings

| Variable / option | Default | Meaning |
|---|---|---|
| `ECG_WORKDIR` | `./workdir` | where all stage outputs are written |
| `ECG_STAGE2_FILE` | `workdir/stage02` | use a MATLAB `.mat` file instead of Stages 1–2 |
| `ECG_MAX_RECORDS` | `0` (all) | limit the number of records |
| `ECG_SEED` | `42` | random seed (split, training, SHAP sampling) |
| `ECGFOUNDER_CKPT` | auto-download | weights for the optional `ecgfounder` baseline |
| stage01 `--dataset` | `ptbxl` | `ptbxl` or `chapman` |
| stage01 `--label_mode` | `single` | `single`: only records with exactly one superclass; `primary`: one superclass chosen per record |
| stage04/05 `--n_jobs` | `-1` | CPU workers for VMD / feature extraction |
| stage06 `--method` | `mi` | `mi`: mutual-information mRMR (Eq. 12–14); `legacy`: correlation-based unsupervised variant |
| stage08 `--model` | `cardiorelxformer` | `cardiorelxformer`, `cnn_transformer` or `ecgfounder` |
| stage08 `--epochs` | 30 | training epochs |
| stage08 `--no_vmd` | off | train without the 5 VMD IMF input channels |

### Approximate run time (≈5,000 records, Colab)

| Stage | Time |
|---|---|
| 1–3 | a few minutes |
| 4 VMD | 1–2 h on 2 CPU cores (the slowest step) |
| 5 Features | 30–60 min (sample entropy dominates) |
| 6–7 | < 5 min |
| 8 CardioRelXFormer, 30 epochs | ~20–40 min on a T4 GPU |
| 9–11 | < 10 min |
| Ablation (5 models) | ~1.5–3 h on a T4 GPU |

## 5. Method details

**Stage 2 – DWT.** Each lead → `wavedec(db6, 6)`; each detail band is soft-thresholded with the universal threshold λ = σ·√(2 ln N), σ = median(|d|)/0.6745; the approximation is kept (Eq. 4). `--remove_baseline` additionally removes the level-9 approximation (baseline wander).

**Stage 3 – Pan-Tompkins.** Integer low-pass and high-pass filters, 5-point derivative (Eq. 5), squaring, 150 ms moving-window integration (Eq. 6), threshold = 0.35 × max of the integrated signal in seconds 1–5, 250 ms refractory period, R-peak refined within ±75 ms on the band-passed signal.

**Stage 4 – VMD.** `vmdpy`, K = 5, α = 2000, τ = 0, tol = 1e-7, applied to the detection lead (lead II) of each record.

**Stage 5 – Features (26).** Computed on the VMD reconstruction Σ IMFₖ:
temporal (mean, RMS, std, energy, peak-to-peak, RR mean/std), statistical (skewness, kurtosis, variance),
frequency (Welch PSD → dominant frequency, spectral centroid, bandwidth, normalised spectral entropy),
time–frequency (db4 level-4 sub-band energies A, L4…L1, total energy, wavelet entropy),
nonlinear (permutation entropy m=3, sample entropy m=2 r=0.2σ, Hjorth mobility/complexity, Higuchi FD kmax=10).

**Stage 6 – mRMR.** Relevance I(f; C) = mutual information between feature and class (Eq. 12), redundancy = mean mutual information with the already-selected features (Eq. 13); greedy selection of 15 features maximising relevance − redundancy (Eq. 14). Only training records are used.

**Stage 7 – Feature graph and GAT.** Nodes = 15 selected features, directed edges where |Pearson correlation| ≥ 0.15. A 2-layer GAT autoencoder (GATConv 16×4 heads → 8) is trained to reconstruct node values; the averaged attention coefficients give the feature-relationship network (Fig. 11). The graph is saved for Stage 8.

**Stage 8 – CardioRelXFormer.**
* *Signal branch*: 12 DWT-enhanced leads + 5 VMD IMFs (17 × 5000, per-record z-score) → 4 conv blocks (32-64-128-128 filters, kernel 7, BatchNorm, GELU, max-pool 2) → 312 morphology tokens (Eq. 17).
* *Feature branch*: 15 mRMR features (z-scored with training statistics) as node values on the Stage 7 graph → GATConv(1→16×4 heads) → ELU → GATConv(→32) + learned node embedding → 15 feature tokens (Eq. 15–16).
* *Fusion*: [CLS] + positional-encoded signal tokens + feature tokens → 4-layer Transformer encoder (d = 128, 8 heads, FFN 256, dropout 0.2; Eq. 18) → LayerNorm → MLP → Softmax over 5 classes (Eq. 21–22).
* *Training*: stratified 70/15/15 split (seed 42, `workdir/split.npz`, shared with Stage 6), class-weighted cross-entropy (balanced weights capped at 10), AdamW (lr 1e-3, wd 1e-4), cosine schedule, gradient clipping 1.0, batch 32, 30 epochs; the epoch with the best validation macro-F1 is kept.

**Stage 9 – SHAP.** `shap.GradientExplainer` with 50 training records as background explains a class-balanced sample of 30 test records for both inputs: mean |SHAP| per lead / IMF (global and per class, Fig. 13a), a colour-coded waveform for the most confident prediction (Fig. 13b), and mean |SHAP| per ECG feature (global and per class, Fig. 13c).

**Ablation.** Same split and training settings for every variant: CNN on raw signals → + DWT → + VMD channels → + GAT feature branch (pooled fusion) → complete framework (Transformer fusion).

## 6. Reproducing the published PTB-XL results

The results reported in the paper (PTB-XL, 4,936 records, accuracy 84.62 %, macro ROC-AUC 0.9355, MCC 0.7538)
were obtained with the fine-tuned ECGFounder classifier on the DWT-enhanced Stage 2 signals:

```bash
export ECG_WORKDIR=/path/to/workdir_ptbxl
export ECG_STAGE2_FILE=/path/to/ECG_Stage2_Output.mat
python run_all.py --from_stage 3 --to_stage 7
python stage06_mrmr.py --method legacy          # label-free mRMR variant used for Figs. 10-11
python stage07_gat.py
python stage08_classifier.py --model ecgfounder --epochs 15
python stage09_shap.py && python stage10_prediction.py && python stage11_evaluation.py
```

`--model cardiorelxformer` (GAT descriptor branch fused into the classifier) and `ablation_study.py`
implement the extensions described as future work in the paper.

## 7. Outputs and where they appear in the paper

| Paper item | Produced by | File |
|---|---|---|
| Figs. 2–14 | Stages 2–10 | `workdir/stageXX/figures/` |
| Table 1 – per-class metrics, PTB-XL | Stage 11 (PTB-XL work folder) | `workdir_ptbxl/stage11/per_class_metrics.md` |
| Table 2 – per-class metrics, Chapman–Shaoxing | Stage 11 (Chapman work folder) | `workdir_chapman/stage11/per_class_metrics.md` |
| Table 3 – class-wise and average ROC-AUC | Stage 11 | `stage11/per_class_metrics.md`, `stage11/overall_metrics.md` |
| Table 4 – comparison with published work | values taken from the cited articles | – |
| Tables 5–6 – component-wise (ablation) analysis | `ablation_study.py` | `workdir_*/ablation/ablation_results.md` |
| Table 7 – cross-dataset summary | Stage 11 of both work folders | `stage11/per_class_metrics.md` |
| Records and split used | `export_split.py` | `workdir_*/split_record_ids.csv` |

## 8. Repository structure

```
CardioRelXFormer/
├── ecg_pipeline/
│   ├── common.py          # paths, constants, Stage 2 loader (.npy or MATLAB .mat)
│   ├── data.py            # shared split, classifier inputs (signals, IMFs, features, graph)
│   ├── models.py          # CardioRelXFormer, GAT autoencoder, baselines
│   └── train.py           # training loop, prediction, metrics
├── stage01_data_acquisition.py
├── stage02_dwt_enhancement.py
├── stage03_pan_tompkins.py
├── stage04_vmd.py
├── stage05_feature_extraction.py
├── stage06_mrmr.py
├── stage07_gat.py
├── stage08_classifier.py
├── stage09_shap.py
├── stage10_prediction.py
├── stage11_evaluation.py
├── ablation_study.py      # Tables 5-6
├── export_split.py        # record IDs + train/val/test split -> split_record_ids.csv
├── run_all.py             # runs a range of stages in order
├── scripts/download_data.sh
├── notebooks/CardioRelXFormer_Colab.ipynb
├── requirements.txt
├── CITATION.cff           # citation metadata (GitHub "Cite this repository")
├── .zenodo.json           # metadata used by Zenodo when a release is archived
└── LICENSE                # MIT
```

## 9. Data and code availability

* **Code (this repository):** https://github.com/beazmalik18-sys/CardioRelXFormer —
  archived version v1.0.0 on Zenodo: https://doi.org/10.5281/zenodo.XXXXXXX
* **ECG data:** PTB-XL v1.0.3 (https://doi.org/10.13026/kfzx-aw45) and the Chapman–Shaoxing
  12-lead database v1.0.0 (https://doi.org/10.13026/wgex-er52), both on PhysioNet (CC BY 4.0).
  The data are not redistributed here.
* **Cohort and split:** `export_split.py` (run automatically by `run_all.py`) writes the record IDs,
  superclass labels and train/validation/test assignment of every record used, so the cohort and
  split can be rebuilt from the PhysioNet downloads. The split is stratified 70/15/15 with seed 42.
* **Licence:** MIT (see `LICENSE`).

## 10. Citation

If you use this code, please cite the article and the software archive (see `CITATION.cff`):

```bibtex
@article{alqahtani2026cardiorelxformer,
  title   = {An Explainable Graph Attention-Transformer {AI} Framework for Automated
             Multi-Class Diagnosis of Cardiovascular Diseases from 12-Lead {ECG}},
  author  = {Alqahtani, Abdullah and Fatima, Bisma Batool and Alnowaiser, Khaled and
             Altamimi, Manar Mousa and Alabdullah, Bayan and Alhayan, Fatimah and
             Waqar, Muhammad and Jalal, Ahmad},
  journal = {Royal Society Open Science},
  note    = {Submitted},
  year    = {2026}
}

@software{cardiorelxformer_code,
  title   = {CardioRelXFormer},
  author  = {Alqahtani, Abdullah and Fatima, Bisma Batool and Alnowaiser, Khaled and
             Altamimi, Manar Mousa and Alabdullah, Bayan and Alhayan, Fatimah and
             Waqar, Muhammad and Jalal, Ahmad},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/beazmalik18-sys/CardioRelXFormer}
}
```

## 11. Acknowledgements

PTB-XL (Wagner et al., *Scientific Data* 2020); Chapman–Shaoxing (Zheng et al., *Scientific Data* 2020); `vmdpy`, `PyWavelets`, `PyTorch Geometric`, `SHAP`; ECGFounder weights (PKUDigitalHealth) for the optional baseline.
