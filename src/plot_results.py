"""Generate training curves, confusion matrices, and test comparison figures from saved metrics."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from src.settings import FIGURES_DIR, LABELS, METRICS_DIR, TRAIN_SEEDS

MODELS = [
    ("lstm", "LSTM Baseline"),
    ("marbert_original", "Original MARBERT"),
    ("marbert_improved", "Improved MARBERT"),
]


def _load_histories(run_name: str):
    dfs = [pd.read_csv(METRICS_DIR / f"{run_name}_seed{s}_history.csv") for s in TRAIN_SEEDS]
    epochs = dfs[0]["epoch"].values
    return epochs, dfs


def _load_best_epochs(run_name: str):
    best_eps = []
    for s in TRAIN_SEEDS:
        data = json.loads((METRICS_DIR / f"{run_name}_seed{s}_val.json").read_text(encoding="utf-8"))
        best_eps.append(data["best_epoch"])
    return float(np.mean(best_eps))


def plot_training_loss(fig_dir) -> None:
    """Plot 3-seed mean ± std train and validation loss across epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    for ax, (run_name, title) in zip(axes, MODELS):
        epochs, dfs = _load_histories(run_name)
        tr = np.array([df["train_loss"].values for df in dfs])
        va = np.array([df["val_loss"].values for df in dfs])

        tr_m, tr_s = tr.mean(axis=0), tr.std(axis=0, ddof=1)
        va_m, va_s = va.mean(axis=0), va.std(axis=0, ddof=1)

        ax.plot(epochs, tr_m, label="Train Loss", color="#1f77b4", linewidth=2)
        ax.fill_between(epochs, tr_m - tr_s, tr_m + tr_s, color="#1f77b4", alpha=0.18)
        ax.plot(epochs, va_m, label="Val Loss", color="#d62728", linewidth=2)
        ax.fill_between(epochs, va_m - va_s, va_m + va_s, color="#d62728", alpha=0.18)

        avg_best = _load_best_epochs(run_name)
        ax.axvline(avg_best, color="#555555", linestyle="--", linewidth=1.2, label=f"Avg best ep ({avg_best:.1f})")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Training and Validation Loss (3-Seed Mean ± Std)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves_loss.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_f1pn(fig_dir) -> None:
    """Plot 3-seed mean ± std validation F1-PN and accuracy across epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True, sharey=True)
    for ax, (run_name, title) in zip(axes, MODELS):
        epochs, dfs = _load_histories(run_name)
        f1 = np.array([df["val_f1_pn"].values for df in dfs])
        acc = np.array([df["val_accuracy"].values for df in dfs])

        f1_m, f1_s = f1.mean(axis=0), f1.std(axis=0, ddof=1)
        acc_m, acc_s = acc.mean(axis=0), acc.std(axis=0, ddof=1)

        ax.plot(epochs, f1_m, label="Val F1-PN", color="#2ca02c", linewidth=2)
        ax.fill_between(epochs, f1_m - f1_s, f1_m + f1_s, color="#2ca02c", alpha=0.18)
        ax.plot(epochs, acc_m, label="Val Accuracy", color="#ff7f0e", linewidth=2)
        ax.fill_between(epochs, acc_m - acc_s, acc_m + acc_s, color="#ff7f0e", alpha=0.18)

        avg_best = _load_best_epochs(run_name)
        ax.axvline(avg_best, color="#555555", linestyle="--", linewidth=1.2, label=f"Avg best ep ({avg_best:.1f})")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.25, 0.92)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

    axes[0].set_ylabel("Score")
    fig.suptitle("Validation F1-PN and Accuracy Across Epochs (3-Seed Mean ± Std)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves_f1pn.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: dict, fig_dir) -> None:
    """Plot 1x3 test confusion matrix heatmaps (mean counts and row percentages)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (run_name, title) in zip(axes, MODELS):
        cm = np.array(results["main_models"][run_name]["summary"]["mean_confusion_matrix"], dtype=np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100.0

        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]:.1f}\n({pct[i, j]:.1f}%)"

        sns.heatmap(
            pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=LABELS,
            yticklabels=LABELS,
            ax=ax,
            annot_kws={"size": 9.5},
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Test Confusion Matrices (3-Seed Mean Count & Row %)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: dict, fig_dir) -> None:
    """Plot grouped bar chart of Test Accuracy, F1-PN, and Macro F1 with std error bars."""
    metrics = [("accuracy", "Accuracy"), ("f1_pn", "F1-PN"), ("macro_f1", "Macro F1")]
    x = np.arange(len(metrics))
    width = 0.24
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for idx, ((run_name, label), color) in enumerate(zip(MODELS, colors)):
        s = results["main_models"][run_name]["summary"]
        means = [s[m]["mean"] for m, _ in metrics]
        stds = [s[m]["std"] for m, _ in metrics]
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=label, color=color, alpha=0.9)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                mean + std + 0.012,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    zs_acc = results["zero_shot_reference_not_baseline"]["accuracy"]
    ax.axhline(
        zs_acc,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Dataset zero-shot Acc ref ({zs_acc:.3f}, not baseline)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in metrics], fontsize=11)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Test Score", fontsize=11)
    ax.set_title("Test Set Comparison (3-Seed Mean ± Std, n = 343)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(results: dict, fig_dir) -> None:
    """Plot per-class test F1 scores with std error bars across the three main models."""
    x = np.arange(len(LABELS))
    width = 0.24
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for idx, ((run_name, label), color) in enumerate(zip(MODELS, colors)):
        pc = results["main_models"][run_name]["summary"]["per_class"]
        means = [pc[c]["f1"]["mean"] for c in LABELS]
        stds = [pc[c]["f1"]["std"] for c in LABELS]
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=label, color=color, alpha=0.9)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                mean + std + 0.012,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_ylim(0.0, 1.04)
    ax.set_ylabel("Test F1 Score", fontsize=11)
    ax.set_title("Per-Class Test F1 Scores (3-Seed Mean ± Std, n = 343)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, text, facecolor, edgecolor="#333333", textcolor="#111111", fontsize=9.2, bold=False):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
    )


def plot_architecture_diagram(fig_dir) -> None:
    """Draw side-by-side block diagrams for MARBERT and the 1-layer LSTM baseline."""
    fig, ax = plt.subplots(figsize=(13.6, 6.8))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(7.0, 7.3, "Model Architectures & Layer Sizes", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(2.7, 6.8, "MARBERT Classifier (~162.8M params)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1b4f72")
    ax.text(11.1, 6.8, "1-Layer LSTM Baseline (~12.9M params)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#4a4a4a")

    marbert_blocks = [
        (6.05, "Arabic Tweet (Raw Input)", "#f4f6f7"),
        (5.15, "Paper Clean + WordPiece Tokenizer\n(vocab = 100,000, max_len = 256)", "#eaf2f8"),
        (4.20, "Token + Position + Segment Embeddings\nOutput shape: (B, L, 768)", "#d4e6f1"),
        (3.15, "12x Transformer Encoder Layers\n(12 heads, hidden = 768, FFN = 3072, dropout = 0.1)", "#a9cce3"),
        (2.15, "[CLS] Token + BertPooler\nLinear (768 -> 768) + Tanh", "#d4e6f1"),
        (1.25, "Dropout (0.1) + Linear Head (768 -> 3)", "#d5f5e3"),
        (0.42, "Softmax -> Neg / Neu / Pos", "#abebc6"),
    ]
    for idx, (y, label, color) in enumerate(marbert_blocks):
        _draw_box(ax, 2.7, y, 4.7, 0.62 if "\n" in label else 0.50, label, color, edgecolor="#2471a3", bold=(idx in (0, 6)))
        if idx < len(marbert_blocks) - 1:
            y_top = y - (0.31 if "\n" in label else 0.25)
            next_y, next_lbl, _ = marbert_blocks[idx + 1]
            y_bot = next_y + (0.31 if "\n" in next_lbl else 0.25)
            ax.annotate("", xy=(2.7, y_bot), xytext=(2.7, y_top), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2471a3"))

    # Improved MARBERT training-only callout placed cleanly in the center gap
    _draw_box(
        ax,
        6.9,
        2.75,
        2.3,
        1.65,
        "Improved MARBERT\n(Training Only)\n\n2 dropout passes\n+ Sym. KL (alpha=0.5)\n+ Label Smooth (0.1)\n(Same inference)",
        "#fdebd0",
        edgecolor="#ca6f1e",
        fontsize=8.3,
        bold=False,
    )
    ax.annotate("", xy=(5.12, 3.15), xytext=(5.70, 3.15), arrowprops=dict(arrowstyle="->", lw=1.4, ls="--", color="#ca6f1e"))

    lstm_blocks = [
        (6.05, "Arabic Tweet (Raw Input)", "#f4f6f7"),
        (5.15, "MARBERT WordPiece IDs\n(vocab = 100,000, max_len = 256)", "#f2f3f4"),
        (4.15, "Random Embedding Layer (No Pretraining)\nEmbedding(100,000 -> 128), shape: (B, L, 128)", "#e5e7e9"),
        (3.05, "1-Layer Unidirectional LSTM\n(input = 128 -> hidden = 128, packed)", "#d7dbdd"),
        (2.05, "Final Hidden State h_T\nshape: (B, 128)", "#e5e7e9"),
        (1.20, "Dropout (0.3) + Linear Head (128 -> 3)", "#eaeded"),
        (0.42, "Softmax -> Neg / Neu / Pos", "#d5dbdb"),
    ]
    for idx, (y, label, color) in enumerate(lstm_blocks):
        _draw_box(ax, 11.1, y, 4.5, 0.62 if "\n" in label else 0.50, label, color, edgecolor="#566573", bold=(idx in (0, 6)))
        if idx < len(lstm_blocks) - 1:
            y_top = y - (0.31 if "\n" in label else 0.25)
            next_y, next_lbl, _ = lstm_blocks[idx + 1]
            y_bot = next_y + (0.31 if "\n" in next_lbl else 0.25)
            ax.annotate("", xy=(11.1, y_bot), xytext=(11.1, y_top), arrowprops=dict(arrowstyle="->", lw=1.3, color="#566573"))

    fig.tight_layout()
    fig.savefig(fig_dir / "architecture_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sns.set_style("whitegrid")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((METRICS_DIR / "test_results.json").read_text(encoding="utf-8"))

    plot_training_loss(FIGURES_DIR)
    plot_training_f1pn(FIGURES_DIR)
    plot_confusion_matrices(results, FIGURES_DIR)
    plot_model_comparison(results, FIGURES_DIR)
    plot_per_class_f1(results, FIGURES_DIR)
    plot_architecture_diagram(FIGURES_DIR)
    print(f"Saved 6 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
