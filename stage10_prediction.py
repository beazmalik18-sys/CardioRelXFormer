"""
STAGE 10: MULTI-CLASS CARDIAC DISEASE PREDICTION (Softmax, paper Eq. 21-22)
Applies softmax to the Stage 8 logits for every test record and takes the arg-max
class (NORM / MI / STTC / CD / HYP). Also provides predict_ecg() for single records.

Output : workdir/stage10/test_predictions.csv  (record, true, predicted, probabilities)
         workdir/stage10/figures/confusion_matrix.png, roc_curves.png,
                                 sample_prediction.png, fig14_prediction_grid.png
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ecg_pipeline.common import stage_dir, fig_dir, LEAD_NAMES, CLASS_DISPLAY
from stage08_classifier import prepare_data, load_trained_model


def predict_probs(model, X, idx, device, batch_size=64):
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            xb = torch.from_numpy(X[idx[s:s + batch_size]]).to(device)
            out.append(F.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out)


def predict_ecg(signal, model, classes, device):
    """signal: (12, 5000) array, already z-scored. Returns class, confidence and probabilities."""
    x = torch.from_numpy(np.asarray(signal, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        p = F.softmax(model(x), 1).cpu().numpy()[0]
    k = int(p.argmax())
    return {"predicted_class": classes[k], "confidence": float(p[k]),
            "probabilities": dict(zip(classes, p.astype(float)))}


def main():
    from sklearn.metrics import confusion_matrix, roc_curve, auc
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("===== STAGE 10: SOFTMAX PREDICTION =====")
    X, y, classes, tr, va, te, data = prepare_data()
    model, cfg = load_trained_model(device)
    n = len(classes)
    probs = predict_probs(model, X, te, device)
    pred = probs.argmax(1); true = y[te]

    out = stage_dir(10)
    df = pd.DataFrame({"record_idx": te, "record_id": data["record_ids"][te],
                       "true": [classes[i] for i in true], "predicted": [classes[i] for i in pred],
                       **{f"p_{c}": probs[:, k] for k, c in enumerate(classes)}})
    df.to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    print(f"Test accuracy: {(pred == true).mean():.4f}  ({len(te)} records)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.gridspec import GridSpec
    fd = fig_dir(10)

    cm = confusion_matrix(true, pred, labels=range(n))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (test set, n={len(te)})")
    plt.tight_layout(); plt.savefig(os.path.join(fd, "confusion_matrix.png"), dpi=200); plt.close()

    plt.figure(figsize=(8, 7))
    for k, c in enumerate(classes):
        if (true == k).any() and (true != k).any():
            fpr, tpr, _ = roc_curve(true == k, probs[:, k])
            plt.plot(fpr, tpr, label=f"{c} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("One-vs-rest ROC curves")
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(fd, "roc_curves.png"), dpi=200); plt.close()

    r = predict_ecg(X[te[0]], model, classes, device)
    items = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])
    plt.figure(figsize=(8, 4))
    plt.bar([CLASS_DISPLAY.get(k, k) for k, _ in items], [v for _, v in items],
            color=["seagreen" if k == r["predicted_class"] else "lightgray" for k, _ in items])
    plt.ylabel("Softmax probability"); plt.xticks(rotation=20)
    plt.title(f"Predicted: {r['predicted_class']} | True: {classes[true[0]]}")
    plt.tight_layout(); plt.savefig(os.path.join(fd, "sample_prediction.png"), dpi=200); plt.close()

    # Fig. 14: one example per class (most confident correct one if available)
    conf = probs[np.arange(len(te)), pred]
    picks = []
    for k in range(n):
        m = np.where((true == k) & (pred == k))[0]
        if not len(m):
            m = np.where(true == k)[0]
        if len(m):
            picks.append(m[np.argmax(conf[m])])
    fig = plt.figure(figsize=(12, 2.8 * ((len(picks) + 1) // 2)), facecolor="white")
    gs = GridSpec((len(picks) + 1) // 2, 2, figure=fig, hspace=0.6, wspace=0.25)
    for a, j in enumerate(picks):
        ax = fig.add_subplot(gs[a // 2, :] if (a == len(picks) - 1 and len(picks) % 2) else gs[a // 2, a % 2])
        sig = X[te[j]]; lead = int(np.abs(sig).mean(1).argmax())
        t = np.arange(sig.shape[1]) / float(data["fs"][te[j]])
        ok = pred[j] == true[j]; col = "#065F46" if ok else "#7F1D1D"
        ax.plot(t, sig[lead], color=col, lw=1.2); ax.set_yticks([]); ax.set_xlim(t[0], t[-1])
        ax.set_title(f"[{'CORRECT' if ok else 'WRONG'}] True: {classes[true[j]]} | Pred: {classes[pred[j]]} "
                     f"({conf[j]:.0%}) | Lead {LEAD_NAMES[lead]}", color=col, fontsize=10, fontweight="bold")
    fig.suptitle("Sample ECG predictions", fontsize=14, fontweight="bold")
    plt.savefig(os.path.join(fd, "fig14_prediction_grid.png"), dpi=200, bbox_inches="tight"); plt.close()
    print(f"Stage 10 complete -> {out}")


if __name__ == "__main__":
    main()
