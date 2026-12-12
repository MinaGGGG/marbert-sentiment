"""Metrics, confusion matrices and plots.

The guidelines ask for: the paper's metrics + accuracy + confusion matrix + per-class
precision / recall / F1 (classification).  The paper's sentiment metric is F1-PN:
the macro-F1 over the positive and negative classes only (the neutral class is ignored).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (Colab / Kaggle / servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_metrics(y_true, y_pred, labels, pos_label="positive", neg_label="negative") -> dict:
    ids = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(np.mean(f1)),
        "f1_weighted": float(np.average(f1, weights=support)) if support.sum() else 0.0,
        "per_class": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in ids
        },
    }
    lowered = [name.lower() for name in labels]
    if pos_label in lowered and neg_label in lowered:  # the paper's F1-PN
        pn = [lowered.index(pos_label), lowered.index(neg_label)]
        metrics["f1_pn"] = float(np.mean(f1[pn]))
    else:  # datasets without positive/negative class names: fall back to macro-F1
        metrics["f1_pn"] = metrics["f1_macro"]
    return metrics


def plot_curves(history, path, title="") -> None:
    """Training / validation curves: loss, accuracy and validation F1 per epoch."""
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", label="train")
    axes[0].plot(h["epoch"], h["val_loss"], marker="o", label="validation")
    axes[0].set_title("Loss (cross-entropy)")
    axes[1].plot(h["epoch"], h["train_acc"], marker="o", label="train")
    axes[1].plot(h["epoch"], h["val_acc"], marker="o", label="validation")
    axes[1].set_title("Accuracy")
    axes[2].plot(h["epoch"], h["val_f1_pn"], marker="o", label="validation F1-PN")
    axes[2].plot(h["epoch"], h["val_f1_macro"], marker="o", label="validation macro-F1")
    axes[2].set_title("Validation F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, labels, path, title="") -> None:
    """Confusion matrix: colour = share of the true class, text = count (and %)."""
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    share = cm / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2, 1.4 * len(labels) + 1.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_eval_artifacts(out_dir, prefix, y_true, y_pred, probs, labels, metrics, texts=None) -> None:
    """Write confusion matrix (csv + png), per-class report and predictions for one split."""
    out_dir = Path(out_dir)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"{prefix}_confusion_matrix.csv")
    plot_confusion(cm, labels, out_dir / f"{prefix}_confusion_matrix.png", f"{prefix} confusion matrix")
    pd.DataFrame(metrics["per_class"]).T.astype({"support": int}).to_csv(out_dir / f"{prefix}_per_class_report.csv")
    preds = pd.DataFrame({"true": [labels[i] for i in y_true], "pred": [labels[i] for i in y_pred]})
    for j, name in enumerate(labels):
        preds[f"prob_{name}"] = probs[:, j]
    if texts is not None:
        preds.insert(0, "text", texts)
    preds.to_csv(out_dir / f"{prefix}_predictions.csv", index=False, encoding="utf-8")
