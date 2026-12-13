import os
import warnings
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.utils import CLASS_NAMES

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Compute paper metrics (Accuracy, F1^PN) and guideline metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], zero_division=0
    )
    # Paper metric F1^PN (Appendix A.2): macro-F1 over Negative (0) and Positive (2) only.
    f1_pn = float((f1[0] + f1[2]) / 2.0)
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2]).tolist()
    report_str = classification_report(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    return {
        "accuracy": acc,
        "f1_pn": f1_pn,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_str,
    }

def plot_training_curves(
    history: list[dict],
    title: str,
    save_path: Path,
    metric_key: str = "val_macro_f1",
    metric_label: str = "Macro F1",
) -> None:
    """Plot training/validation loss and validation metric across epochs."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_metric = [row.get(metric_key.replace("val_", "train_"), None) for row in history]
    val_metric = [row[metric_key] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, marker="o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", markersize=3, label="Val Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if all(v is not None for v in train_metric):
        axes[1].plot(epochs, train_metric, marker="o", markersize=3, label=f"Train {metric_label}")
    axes[1].plot(epochs, val_metric, marker="s", markersize=3, label=f"Val {metric_label}")
    if "val_f1_pn" in history[0]:
        axes[1].plot(
            epochs,
            [row["val_f1_pn"] for row in history],
            linestyle="--",
            marker="^",
            markersize=3,
            label="Val F1^PN (Paper)",
        )
    axes[1].set_title(f"{title} — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: list[list[int]],
    title: str,
    save_path: Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> None:
    """Save a heatmap confusion matrix figure."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
