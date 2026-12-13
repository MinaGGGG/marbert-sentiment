"""Build the report tables from finished runs: mean ± std over seeds, plus the paper's number.

  python -m src.summarize --experiments paper v2_lr_schedule baseline_bilstm --seeds 1 2 3 \
      --paper-dataset ArSAS --paper-model MARBERT

Writes results/<data folder>/summary.md and summary.csv.
Numbers are in percent. The paper's number comes from a DIFFERENT dataset, so it is a
reference point, not a like-for-like comparison.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_json

METRICS = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("f1_pn", "F1-PN")]


def _mean_std(values):
    values = np.asarray(values, dtype=float) * 100
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return values.mean(), std


def _fmt(values):
    mean, std = _mean_std(values)
    return f"{mean:.2f} ± {std:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", required=True, help="config names, e.g. paper v2_lr_schedule baseline_bilstm")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper-dataset", default=None, help="dataset name from paper_reference/sa_results.json, e.g. ArSAS")
    ap.add_argument("--paper-model", default="MARBERT", choices=["MARBERT", "ARBERT"])
    ap.add_argument("--reference", default=None, help="experiment the deltas are computed against (default: first)")
    args = ap.parse_args()

    root = Path(args.results) / Path(args.data_dir).name
    runs = {}
    for name in args.experiments:
        found = []
        for seed in args.seeds:
            path = root / name / f"seed_{seed}" / "run_summary.json"
            if path.exists():
                found.append(load_json(path))
            else:
                print(f"warning: missing {path}")
        if found:
            runs[name] = found
    if not runs:
        raise SystemExit("no finished runs found")

    lines, csv_rows = [], []

    # ---- test table (the one the report needs) -------------------------------------------------
    lines += [f"### Test results (mean ± std over seeds, %) - data: `{root.name}`", "",
              "| Model | Seeds | Accuracy | Macro-F1 | F1-PN | Best epoch (mean) |", "|---|---|---|---|---|---|"]
    if args.paper_dataset:
        ref = load_json(Path(__file__).resolve().parent.parent / "paper_reference" / "sa_results.json")
        entry = ref["datasets"].get(args.paper_dataset)
        if entry is None:
            print(f"warning: '{args.paper_dataset}' not in paper_reference/sa_results.json")
        else:
            value = f"{entry[args.paper_model]:.2f}"
            cells = {"accuracy": "-", "f1_macro": "-", "f1_pn": "-"}
            cells["accuracy" if entry["metric"] == "accuracy" else "f1_pn"] = value
            lines.append(f"| Paper: {args.paper_model} on {args.paper_dataset} (other dataset) | - | "
                         f"{cells['accuracy']} | {cells['f1_macro']} | {cells['f1_pn']} | - |")
    test_runs = {n: [r for r in rs if r["test"] is not None] for n, rs in runs.items()}
    for name, rs in test_runs.items():
        if not rs:
            continue
        cells = [_fmt([r["test"][key] for r in rs]) for key, _ in METRICS]
        best_epoch = np.mean([r["best_epoch"] for r in rs])
        lines.append(f"| Ours: {name} | {len(rs)} | {' | '.join(cells)} | {best_epoch:.1f} |")
        row = {"experiment": name, "split": "test", "n_seeds": len(rs)}
        for key, _ in METRICS:
            mean, std = _mean_std([r["test"][key] for r in rs])
            row[f"{key}_mean"], row[f"{key}_std"] = round(mean, 3), round(std, 3)
        csv_rows.append(row)

    # ---- differences with respect to the reference experiment ----------------------------------
    ref_name = args.reference or args.experiments[0]
    if ref_name in test_runs and test_runs[ref_name]:
        lines += ["", f"### Difference to `{ref_name}` on the test split (percentage points, mean over seeds)", "",
                  "| Model | Δ Accuracy | Δ Macro-F1 | Δ F1-PN |", "|---|---|---|---|"]
        base = {key: np.mean([r["test"][key] for r in test_runs[ref_name]]) * 100 for key, _ in METRICS}
        for name, rs in test_runs.items():
            if name == ref_name or not rs:
                continue
            deltas = [np.mean([r["test"][key] for r in rs]) * 100 - base[key] for key, _ in METRICS]
            lines.append(f"| {name} | " + " | ".join(f"{d:+.2f}" for d in deltas) + " |")

    # ---- validation table ----------------------------------------------------------------------
    lines += ["", "### Validation results (best epoch, mean ± std over seeds, %)", "",
              "| Model | Seeds | Accuracy | Macro-F1 | F1-PN |", "|---|---|---|---|---|"]
    for name, rs in runs.items():
        cells = [_fmt([r["best_val"][key] for r in rs]) for key, _ in METRICS]
        lines.append(f"| {name} | {len(rs)} | {' | '.join(cells)} |")
        row = {"experiment": name, "split": "validation", "n_seeds": len(rs)}
        for key, _ in METRICS:
            mean, std = _mean_std([r["best_val"][key] for r in rs])
            row[f"{key}_mean"], row[f"{key}_std"] = round(mean, 3), round(std, 3)
        csv_rows.append(row)

    # ---- per-class test table (precision / recall / F1) ----------------------------------------
    lines += ["", "### Per-class test results (mean over seeds, %)", "",
              "| Model | Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|---|"]
    for name, rs in test_runs.items():
        if not rs:
            continue
        for cls in rs[0]["test"]["per_class"]:
            vals = {k: np.mean([r["test"]["per_class"][cls][k] for r in rs]) * 100 for k in ("precision", "recall", "f1")}
            support = rs[0]["test"]["per_class"][cls]["support"]
            lines.append(f"| {name} | {cls} | {vals['precision']:.2f} | {vals['recall']:.2f} | {vals['f1']:.2f} | {support} |")

    text = "\n".join(lines)
    print(text)
    (root / "summary.md").write_text(text + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(root / "summary.csv", index=False)
    print(f"\nsaved: {root / 'summary.md'} and {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
