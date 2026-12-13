"""Aggregate test results across Baseline, Paper MARBERT (3 seeds), and Improved MARBERT (3 seeds)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import CLASS_NAMES, MULTI_SEEDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
PLOTS_DIR = RESULTS_DIR / "plots"


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_seeds(runs: List[Dict]) -> Dict:
    accs = [r["test_metrics"]["accuracy"] for r in runs]
    f1_pns = [r["test_metrics"]["f1_pn"] for r in runs]
    macro_f1s = [r["test_metrics"]["macro_f1"] for r in runs]
    weighted_f1s = [r["test_metrics"]["weighted_f1"] for r in runs]
    val_macro_f1s = [r["val_metrics"]["macro_f1"] for r in runs]
    val_accs = [r["val_metrics"]["accuracy"] for r in runs]

    per_class = {}
    for cls in CLASS_NAMES:
        precs = [r["test_metrics"]["per_class"][cls]["precision"] for r in runs]
        recs = [r["test_metrics"]["per_class"][cls]["recall"] for r in runs]
        f1s = [r["test_metrics"]["per_class"][cls]["f1"] for r in runs]
        per_class[cls] = {
            "precision_mean": float(np.mean(precs)),
            "precision_std": float(np.std(precs, ddof=0)),
            "recall_mean": float(np.mean(recs)),
            "recall_std": float(np.std(recs, ddof=0)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=0)),
        }

    return {
        "seeds": [r["seed"] for r in runs],
        "n_runs": len(runs),
        "val_accuracy_mean": float(np.mean(val_accs)),
        "val_accuracy_std": float(np.std(val_accs, ddof=0)),
        "val_macro_f1_mean": float(np.mean(val_macro_f1s)),
        "val_macro_f1_std": float(np.std(val_macro_f1s, ddof=0)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=0)),
        "f1_pn_mean": float(np.mean(f1_pns)),
        "f1_pn_std": float(np.std(f1_pns, ddof=0)),
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s, ddof=0)),
        "weighted_f1_mean": float(np.mean(weighted_f1s)),
        "weighted_f1_std": float(np.std(weighted_f1s, ddof=0)),
        "per_class": per_class,
    }


def plot_comparison_bar(
    baseline: Dict,
    paper_agg: Dict,
    improved_agg: Dict,
    save_path: Path,
) -> None:
    metrics = ["Accuracy", "F1^PN (Paper)", "Macro F1"]
    b_vals = [
        baseline["test_metrics"]["accuracy"] * 100,
        baseline["test_metrics"]["f1_pn"] * 100,
        baseline["test_metrics"]["macro_f1"] * 100,
    ]
    p_vals = [
        paper_agg["accuracy_mean"] * 100,
        paper_agg["f1_pn_mean"] * 100,
        paper_agg["macro_f1_mean"] * 100,
    ]
    p_errs = [
        paper_agg["accuracy_std"] * 100,
        paper_agg["f1_pn_std"] * 100,
        paper_agg["macro_f1_std"] * 100,
    ]
    i_vals = [
        improved_agg["accuracy_mean"] * 100,
        improved_agg["f1_pn_mean"] * 100,
        improved_agg["macro_f1_mean"] * 100,
    ]
    i_errs = [
        improved_agg["accuracy_std"] * 100,
        improved_agg["f1_pn_std"] * 100,
        improved_agg["macro_f1_std"] * 100,
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5))
    r1 = ax.bar(x - width, b_vals, width, label="Baseline 1-Layer LSTM (seed 42)", color="#718096")
    r2 = ax.bar(x, p_vals, width, yerr=p_errs, capsize=4, label="Paper MARBERT (3-seed mean)", color="#3182ce")
    r3 = ax.bar(x + width, i_vals, width, yerr=i_errs, capsize=4, label="Improved MARBERT (3-seed mean)", color="#2f855a")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("SAtour Test Performance: Baseline vs. Paper MARBERT vs. Improved MARBERT")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 102)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_paper_vs_improved_curves(paper_run: Dict, improved_run: Dict, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    p_ep = [h["epoch"] for h in paper_run["history"]]
    i_ep = [h["epoch"] for h in improved_run["history"]]

    axes[0].plot(p_ep, [h["val_loss"] for h in paper_run["history"]], marker="o", markersize=3, label="Paper MARBERT Val Loss")
    axes[0].plot(i_ep, [h["val_loss"] for h in improved_run["history"]], marker="s", markersize=3, label="Improved MARBERT Val Loss")
    axes[0].set_title("Validation Loss Comparison (Seed 42)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(p_ep, [h["val_macro_f1"] for h in paper_run["history"]], marker="o", markersize=3, label="Paper MARBERT Val Macro F1")
    axes[1].plot(i_ep, [h["val_macro_f1"] for h in improved_run["history"]], marker="s", markersize=3, label="Improved MARBERT Val Macro F1")
    axes[1].set_title("Validation Macro F1 Comparison (Seed 42)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(paper_tag: str = "paper_marbert", improved_tag: str = "improved_marbert") -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = load_json(RUNS_DIR / "baseline_lstm_seed42.json")

    paper_runs = [load_json(RUNS_DIR / f"{paper_tag}_seed{s}.json") for s in MULTI_SEEDS]
    improved_runs = [load_json(RUNS_DIR / f"{improved_tag}_seed{s}.json") for s in MULTI_SEEDS]

    paper_agg = aggregate_seeds(paper_runs)
    improved_agg = aggregate_seeds(improved_runs)

    summary = {
        "baseline_seed42": {
            "accuracy": baseline["test_metrics"]["accuracy"],
            "f1_pn": baseline["test_metrics"]["f1_pn"],
            "macro_f1": baseline["test_metrics"]["macro_f1"],
            "weighted_f1": baseline["test_metrics"]["weighted_f1"],
            "per_class": baseline["test_metrics"]["per_class"],
            "confusion_matrix": baseline["test_metrics"]["confusion_matrix"],
        },
        "paper_marbert_seed42": {
            "accuracy": paper_runs[0]["test_metrics"]["accuracy"],
            "f1_pn": paper_runs[0]["test_metrics"]["f1_pn"],
            "macro_f1": paper_runs[0]["test_metrics"]["macro_f1"],
            "weighted_f1": paper_runs[0]["test_metrics"]["weighted_f1"],
            "per_class": paper_runs[0]["test_metrics"]["per_class"],
            "confusion_matrix": paper_runs[0]["test_metrics"]["confusion_matrix"],
        },
        "paper_marbert_3seed": paper_agg,
        "improved_marbert_seed42": {
            "accuracy": improved_runs[0]["test_metrics"]["accuracy"],
            "f1_pn": improved_runs[0]["test_metrics"]["f1_pn"],
            "macro_f1": improved_runs[0]["test_metrics"]["macro_f1"],
            "weighted_f1": improved_runs[0]["test_metrics"]["weighted_f1"],
            "per_class": improved_runs[0]["test_metrics"]["per_class"],
            "confusion_matrix": improved_runs[0]["test_metrics"]["confusion_matrix"],
        },
        "improved_marbert_3seed": improved_agg,
    }

    with open(RESULTS_DIR / "summary_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_comparison_bar(
        baseline,
        paper_agg,
        improved_agg,
        PLOTS_DIR / "model_comparison_3seed.png",
    )
    plot_paper_vs_improved_curves(
        paper_runs[0],
        improved_runs[0],
        PLOTS_DIR / "paper_vs_improved_curves.png",
    )

    print("=== 3-Seed Bonus & Core Summary ===")
    print(
        f"Baseline LSTM (seed 42): Acc={baseline['test_metrics']['accuracy']*100:.2f}% | "
        f"F1^PN={baseline['test_metrics']['f1_pn']*100:.2f}% | "
        f"MacroF1={baseline['test_metrics']['macro_f1']*100:.2f}%"
    )
    print(
        f"Paper MARBERT (3-seed): Acc={paper_agg['accuracy_mean']*100:.2f}±{paper_agg['accuracy_std']*100:.2f}% | "
        f"F1^PN={paper_agg['f1_pn_mean']*100:.2f}±{paper_agg['f1_pn_std']*100:.2f}% | "
        f"MacroF1={paper_agg['macro_f1_mean']*100:.2f}±{paper_agg['macro_f1_std']*100:.2f}%"
    )
    print(
        f"Improved MARBERT (3-seed): Acc={improved_agg['accuracy_mean']*100:.2f}±{improved_agg['accuracy_std']*100:.2f}% | "
        f"F1^PN={improved_agg['f1_pn_mean']*100:.2f}±{improved_agg['f1_pn_std']*100:.2f}% | "
        f"MacroF1={improved_agg['macro_f1_mean']*100:.2f}±{improved_agg['macro_f1_std']*100:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate project results and plots.")
    parser.add_argument("--paper-tag", type=str, default="paper_marbert")
    parser.add_argument("--improved-tag", type=str, default="improved_marbert")
    args = parser.parse_args()
    main(args.paper_tag, args.improved_tag)
