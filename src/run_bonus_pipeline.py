"""Validation-only ablation + 3-seed Bonus Improved MARBERT training + final aggregation."""

import contextlib
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

from src.evaluate_all import main as evaluate_all_main
from src.train_transformer import run_training
from src.utils import DEFAULT_SEED, MULTI_SEEDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
LOG_PATH = RUNS_DIR / "bonus_pipeline.log"


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = [
        {
            "name": "cand_layer_pool_msd_1e5",
            "variant": "layer_pool_msd",
            "lr": 1e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "scheduler_type": "cosine",
            "label_smoothing": 0.05,
            "llrd": 0.95,
            "msd_dropout": 0.3,
        },
        {
            "name": "cand_layer_pool_msd_2e5",
            "variant": "layer_pool_msd",
            "lr": 2e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "scheduler_type": "cosine",
            "label_smoothing": 0.05,
            "llrd": 0.95,
            "msd_dropout": 0.3,
        },
        {
            "name": "cand_bilstm_msd_2e5",
            "variant": "bilstm_msd",
            "lr": 2e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "scheduler_type": "cosine",
            "label_smoothing": 0.05,
            "llrd": 0.95,
            "msd_dropout": 0.3,
        },
    ]

    ablation_results = []
    with open(LOG_PATH, "w", encoding="utf-8") as log_f:
        for cfg in candidates:
            with contextlib.redirect_stdout(log_f), contextlib.redirect_stderr(log_f):
                res = run_training(
                    mode="improved",
                    seed=DEFAULT_SEED,
                    variant=cfg["variant"],
                    epochs=15,
                    batch_size=32,
                    max_length=128,
                    lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"],
                    warmup_ratio=cfg["warmup_ratio"],
                    scheduler_type=cfg["scheduler_type"],
                    label_smoothing=cfg["label_smoothing"],
                    llrd=cfg["llrd"],
                    msd_dropout=cfg["msd_dropout"],
                    skip_test=True,
                    run_tag=cfg["name"],
                )
            vm = res["val_metrics"]
            ablation_results.append(
                {
                    "config": cfg,
                    "best_epoch": res["best_epoch"],
                    "val_loss": res["val_loss"],
                    "val_accuracy": vm["accuracy"],
                    "val_f1_pn": vm["f1_pn"],
                    "val_macro_f1": vm["macro_f1"],
                }
            )
            print(
                f"[Val Ablation] {cfg['name']}: val_acc={vm['accuracy']:.4f}, "
                f"val_macro_f1={vm['macro_f1']:.4f}, val_f1_pn={vm['f1_pn']:.4f}, "
                f"val_loss={res['val_loss']:.4f} (epoch {res['best_epoch']})",
                flush=True,
            )

    # Pick winner strictly on validation Macro F1 (tie-break: lower val_loss)
    best_entry = max(
        ablation_results,
        key=lambda x: (x["val_macro_f1"], -x["val_loss"]),
    )
    best_cfg = best_entry["config"]

    with open(RESULTS_DIR / "val_ablation.json", "w", encoding="utf-8") as f:
        json.dump(
            {"candidates": ablation_results, "winner": best_entry},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[Winner Selected on Val] {best_cfg['name']}", flush=True)

    # Run winning configuration across all 3 seeds (single test eval per seed)
    with open(LOG_PATH, "a", encoding="utf-8") as log_f:
        for s in MULTI_SEEDS:
            with contextlib.redirect_stdout(log_f), contextlib.redirect_stderr(log_f):
                res = run_training(
                    mode="improved",
                    seed=s,
                    variant=best_cfg["variant"],
                    epochs=15,
                    batch_size=32,
                    max_length=128,
                    lr=best_cfg["lr"],
                    weight_decay=best_cfg["weight_decay"],
                    warmup_ratio=best_cfg["warmup_ratio"],
                    scheduler_type=best_cfg["scheduler_type"],
                    label_smoothing=best_cfg["label_smoothing"],
                    llrd=best_cfg["llrd"],
                    msd_dropout=best_cfg["msd_dropout"],
                    skip_test=False,
                    run_tag="improved_marbert",
                )
            tm = res["test_metrics"]
            print(
                f"[Improved MARBERT | seed={s}] test_acc={tm['accuracy']:.4f}, "
                f"test_f1_pn={tm['f1_pn']:.4f}, test_macro_f1={tm['macro_f1']:.4f}",
                flush=True,
            )

    evaluate_all_main(paper_tag="paper_marbert", improved_tag="improved_marbert")


if __name__ == "__main__":
    main()
