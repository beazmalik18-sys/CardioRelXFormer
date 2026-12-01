# CardioRelXFormer

**An explainable, relational, multi-domain framework for multi-class ECG-based cardiac disease classification**

Code for the paper *"CardioRelXFormer: An Explainable Relational Multi-Domain Framework for Multi-Class ECG-Based Cardiac Disease Classification"* (M. Aziz, H. Alsolai, M. Faisal, B. Alabdullah, F. Alhayan, M. Alonazi, A. Jalal).

The pipeline classifies 12-lead ECG records into five diagnostic superclasses:
**NORM** (normal), **MI** (myocardial infarction), **STTC** (ST/T change), **CD** (conduction disturbance) and **HYP** (hypertrophy).

---

## 1. Pipeline overview

```
 PTB-XL 12-lead ECG
        │
 ┌──────▼──────┐  ┌────────────┐  ┌──────────────┐  ┌──────────┐  ┌──────────────────┐
 │ 1 Acquisition│─▶│ 2 DWT       │─▶│ 3 Pan-Tompkins│─▶│ 4 VMD     │─▶│ 5 Multi-domain    │
 │  + labels    │  │  denoising  │  │  R-peaks      │  │  5 IMFs   │  │  features (26)    │
 └─────────────┘  └─────┬──────┘  └──────────────┘  └──────────┘  └────────┬─────────┘
                        │                                                   │
                        │                                     ┌─────────────▼──────────┐
                        │                                     │ 6 mRMR (top 15)         │
                        │                                     └─────────────┬──────────┘
                        │                                     ┌─────────────▼──────────┐
                        │                                     │ 7 GAT feature relations │
                        │                                     └────────────────────────┘
                 ┌──────▼──────────────┐  ┌──────────┐  ┌──────────────┐  ┌────────────┐
                 │ 8 Deep classifier    │─▶│ 9 SHAP    │  │ 10 Softmax    │─▶│ 11 Metrics │
                 │  (12-lead signals)   │  │           │  │  prediction   │  │            │
                 └─────────────────────┘  └──────────┘  └──────────────┘  └────────────┘
```

| Stage | Script | Paper section | What it does | Main output | Figure |
|---|---|---|---|---|---|
| 1 | `stage01_data_acquisition.py` | 3.1 | Reads PTB-XL (500 Hz, 10 s), maps SCP codes to one superclass per record | `stage01/signals.npy`, `meta.npz` | – |
| 2 | `stage02_dwt_enhancement.py` | 3.2 | DWT (db6, level 6) soft-threshold denoising of every lead | `stage02/signals.npy`, `meta.npz` | Fig. 2 |
| 3 | `stage03_pan_tompkins.py` | 3.3 | Pan-Tompkins R-peak detection on lead II, RR intervals, beat windows (−0.25 s / +0.40 s) | `stage03/ECG_Stage3_Output.npz` | Fig. 3 |
| 4 | `stage04_vmd.py` | 3.4 | VMD into K = 5 IMFs (α = 2000) | `stage04/vmd_modes.npy` | Fig. 4 |
| 5 | `stage05_feature_extraction.py` | 3.5 | Temporal, statistical, frequency, wavelet and nonlinear features | `stage05/ECG_Stage5_Features.csv` | Figs. 5–9 |
| 6 | `stage06_mrmr.py` | 3.6 | mRMR selection of 15 features | `stage06/ECG_Stage6_Selected_Features.csv` | Fig. 10 |
| 7 | `stage07_gat.py` | 3.7 | GAT autoencoder over the feature graph; attention = feature relationships | `stage07/gat_attention_edges.csv`, embeddings | Fig. 11 |
| 8 | `stage08_classifier.py` | 3.8 | Trains the 5-class classifier (ECGFounder fine-tuning or CNN-Transformer) | `stage08/best_model.pt` | Fig. 12 |
| 9 | `stage09_shap.py` | 3.9 | SHAP (expected gradients) lead importance + waveform attribution | `stage09/lead_importance.csv` | Fig. 13 |
| 10 | `stage10_prediction.py` | 3.10 | Softmax probabilities, predicted class, ROC curves | `stage10/test_predictions.csv` | Fig. 14 |
| 11 | `stage11_evaluation.py` | 4.2–4.3 | Precision, recall, specificity, F1, ROC-AUC, MCC | `stage11/*_metrics.csv / .md` | – |

Shared code lives in `ecg_pipeline/` (`common.py`: paths, data loading; `models.py`: GAT, CNN-Transformer, ECGFounder).

---

## 2. Installation

Python 3.10+ is recommended. A GPU is strongly recommended for Stage 8–9.

```bash
git clone https://github.com/<your-username>/CardioRelXFormer.git
cd CardioRelXFormer
pip install -r requirements.txt
```

On Google Colab, open **`notebooks/CardioRelXFormer_Colab.ipynb`** — it installs everything and runs every stage cell by cell (see section 4).

## 3. Data

The pipeline uses **PTB-XL v1.0.3** (PhysioNet, open access):

```bash
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
# or download the ZIP from https://physionet.org/content/ptb-xl/1.0.3/
```

Point `--ptbxl_dir` to the folder that contains `ptbxl_database.csv`.

Stage 8 downloads the public **ECGFounder** 12-lead checkpoint automatically from
[huggingface.co/PKUDigitalHealth/ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder)
(`12_lead_ECGFounder.pth`). To use a copy you already have, set `ECGFOUNDER_CKPT=/path/12_lead_ECGFounder.pth`.

## 4. How to run

All outputs go to one working folder chosen with the `ECG_WORKDIR` environment variable
(default `./workdir`). Each stage reads the previous stage's output from there, so stages can be
re-run individually.

**Whole pipeline from raw PTB-XL:**
```bash
export ECG_WORKDIR=/path/to/workdir
python run_all.py --ptbxl_dir /path/to/ptb-xl-1.0.3
```

**Start from an existing MATLAB Stage 2 file** (`ECG_Stage2_Output.mat`, v7.3 struct array `ECG_DB`
with fields `signal`, `label`, `fs`, `record_id`). Stages 1–2 are skipped and this file is used
directly — this reproduces the record set used in the paper:
```bash
export ECG_WORKDIR=/path/to/workdir
export ECG_STAGE2_FILE=/path/to/ECG_Stage2_Output.mat
python run_all.py --from_stage 3
```

**Single stages:**
```bash
python stage06_mrmr.py --method mi            # or: --method legacy
python stage08_classifier.py --model ecgfounder --epochs 15
python stage08_classifier.py --model cnn_transformer --epochs 30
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
| `ECGFOUNDER_CKPT` | auto-download | path to `12_lead_ECGFounder.pth` |
| stage01 `--label_mode` | `single` | `single`: only records with exactly one superclass; `primary`: highest-likelihood superclass |
| stage04/05 `--n_jobs` | `-1` | CPU workers for VMD / feature extraction |
| stage06 `--method` | `mi` | `mi`: mutual-information mRMR (paper Eq. 12–14); `legacy`: original unsupervised variant |
| stage08 `--model` | `ecgfounder` | `ecgfounder` or `cnn_transformer` |

### Approximate run time (≈5,000 records, Colab)

| Stage | Time |
|---|---|
| 1–3 | a few minutes |
| 4 VMD | 1–2 h on 2 CPU cores (the slowest step) |
| 5 Features | 30–60 min (sample entropy dominates) |
| 6–7 | < 5 min |
| 8 ECGFounder, 15 epochs | ~20–40 min on a T4 GPU |
| 9–11 | < 10 min |

## 5. Method details

**Stage 2 – DWT.** Each lead → `wavedec(db6, 6)`; each detail band is soft-thresholded with the universal threshold λ = σ·√(2 ln N), σ = median(|d|)/0.6745; the approximation is kept (Eq. 4). `--remove_baseline` additionally removes the level-9 approximation (baseline wander).

**Stage 3 – Pan-Tompkins.** Integer low-pass and high-pass filters, 5-point derivative (Eq. 5), squaring, 150 ms moving-window integration (Eq. 6), threshold = 0.35 × max of the integrated signal in seconds 1–5, 250 ms refractory period, R-peak refined within ±75 ms on the band-passed signal.

**Stage 4 – VMD.** `vmdpy`, K = 5, α = 2000, τ = 0, tol = 1e-7, applied to the detection lead (lead II) of each record.

**Stage 5 – Features (26).** Computed on the VMD reconstruction Σ IMFₖ:
temporal (mean, RMS, std, energy, peak-to-peak, RR mean/std), statistical (skewness, kurtosis, variance),
frequency (Welch PSD → dominant frequency, spectral centroid, bandwidth, normalised spectral entropy),
time–frequency (db4 level-4 sub-band energies A, L4…L1, total energy, wavelet entropy),
nonlinear (permutation entropy m=3, sample entropy m=2 r=0.2σ, Hjorth mobility/complexity, Higuchi FD kmax=10).

**Stage 6 – mRMR.** Greedy selection of 15 features maximising relevance − mean redundancy.

**Stage 7 – GAT.** Nodes = 15 selected features (z-scored value per record), edges where |corr| ≥ 0.15; 2-layer GATConv (16×4 heads → 8) autoencoder, 100 epochs, Adam lr 5e-3. Averaged first-layer attention gives the feature-relationship network.

**Stage 8 – Classifier.** Input: 12 × 5000 Stage 2 signal, per-record z-score. Stratified 70/15/15 split (seed 42, saved in `stage08/split.npz`). Cross-entropy with balanced class weights (capped at 10), AdamW, cosine LR, gradient clipping 1.0, best epoch chosen by validation macro-F1.
* `ecgfounder`: Net1D backbone initialised from ECGFounder, new 5-class head, full fine-tuning, lr 1e-4, 15 epochs, batch 32.
* `cnn_transformer`: 3 conv blocks (32-64-128, kernel 7, max-pool 2) → CLS token + sinusoidal positions → 4-layer Transformer encoder (d=128, 8 heads) → MLP head.

**Stage 9 – SHAP.** `shap.GradientExplainer` with 50 training records as background, a class-balanced sample of 30 test records explained; mean |SHAP| per lead (global and per class) and a colour-coded waveform for the most confident prediction.

## 6. Implementation notes (please read)

These points describe exactly what the code does, so that results can be interpreted correctly:

1. **Stages 1–2 were originally run in MATLAB.** The Python versions here follow the same method but the exact record subset and labelling of the original MATLAB run cannot be guaranteed to match. To reproduce the paper's PTB-XL numbers, use the original `ECG_Stage2_Output.mat` via `ECG_STAGE2_FILE`.
2. **Classifier input.** The reported PTB-XL results were produced with `--model ecgfounder`, which classifies the 12-lead Stage 2 signals directly. The Stage 5–7 features, mRMR selection and GAT relationships are computed and analysed (Figs. 5–11) but are **not** fed into the classifier.
3. **VMD and features are per record**, computed on lead II of the full 10 s signal (not on individual heartbeats). Stage 3 beat windows are used for RR features.
4. **mRMR.** `--method mi` implements the mutual-information criterion of the paper. `--method legacy` reproduces the original notebook's unsupervised variant; its variance-based relevance is effectively constant after z-scoring, so selection there is driven by redundancy alone.
5. **Wavelet feature names** follow `pywt.wavedec` order: `wavelet_energy_A` = approximation, `wavelet_energy_L4` … `L1` = detail levels 4 … 1.
6. **Class imbalance** is handled with class-weighted cross-entropy (Stage 8). HYP and MI are very rare in the record set used, so their per-class scores are unstable.
7. **Only PTB-XL** is supported by the data loaders in this repository.

## 7. Repository structure

```
CardioRelXFormer/
├── ecg_pipeline/
│   ├── common.py          # paths, constants, Stage 2 loader (.npy or MATLAB .mat)
│   └── models.py          # GAT autoencoder, CNN-Transformer, ECGFounder (Net1D)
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
├── run_all.py             # runs a range of stages in order
├── notebooks/CardioRelXFormer_Colab.ipynb
└── requirements.txt
```

## 8. Citation

```bibtex
@article{aziz2026cardiorelxformer,
  title   = {CardioRelXFormer: An Explainable Relational Multi-Domain Framework for
             Multi-Class ECG-Based Cardiac Disease Classification},
  author  = {Aziz, Munazza and Alsolai, Hadeel and Faisal, Muhammad and Alabdullah, Bayan and
             Alhayan, Fatimah and Alonazi, Mohammed and Jalal, Ahmad},
  year    = {2026}
}
```

## 9. Acknowledgements

PTB-XL (Wagner et al., *Scientific Data* 2020); ECGFounder pretrained weights (PKUDigitalHealth); `vmdpy`, `PyWavelets`, `PyTorch Geometric`, `SHAP`.
