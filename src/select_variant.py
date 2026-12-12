"""Bonus, stage 1: choose the modification using VALIDATION results only.

Screening runs are made with --no-test, so the test split has not been touched at this point.

  python -m src.select_variant --variants v1_mean_pool v2_lr_schedule v3_combined v4_extras --seed 42
"""
import argparse
from pathlib import Path

import pandas as pd

from .utils import load_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--metric", default="f1_pn", choices=["f1_pn", "f1_macro", "accuracy"])
    args = ap.parse_args()

    root = Path(args.results) / Path(args.data_dir).name
    rows = []
    for name in args.variants:
        path = root / name / f"seed_{args.seed}" / "run_summary.json"
        if not path.exists():
            print(f"missing (not run yet?): {path}")
            continue
        s = load_json(path)
        rows.append({
            "variant": name,
            "best_epoch": s["best_epoch"],
            "val_accuracy": s["best_val"]["accuracy"],
            "val_f1_macro": s["best_val"]["f1_macro"],
            "val_f1_pn": s["best_val"]["f1_pn"],
            "test_used": s["test"] is not None,
        })
    if not rows:
        raise SystemExit("no finished screening runs found")

    table = pd.DataFrame(rows).sort_values(f"val_{args.metric}", ascending=False).reset_index(drop=True)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    table.to_csv(root / "screening_validation.csv", index=False)
    best = table.loc[0, "variant"]
    (root / "best_variant.txt").write_text(best, encoding="utf-8")
    print(f"\nBest on validation ({args.metric}): {best}   -> written to {root / 'best_variant.txt'}")


if __name__ == "__main__":
    main()
