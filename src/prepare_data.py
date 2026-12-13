"""Turn a raw labelled-text CSV into train / val / test CSV files.

Steps (all of them are described in the report's "Preprocessing steps" section):
  1. read the raw file(s) and keep the text and label columns,
  2. optionally map raw label values to class names (--label-map),
  3. apply the paper's light pre-processing (src/preprocess.py),
  4. drop empty texts and duplicated texts (so no review can sit in two splits),
  5. optionally keep a stratified subset (--max-samples) for very large datasets,
  6. split 80 / 10 / 10 with a stratified split and a fixed seed
     (the paper uses the same 80/10/10 rule when a dataset has no official split).

Example (SAtour tweets, the project's dataset; .csv and .xlsx files are both accepted):
  python -m src.prepare_data \
      --input "data/raw/satour/SAtour with zero-shot_Prediction.xlsx" \
      --text-col text --label-col sentiment \
      --label-map "Positive:positive,Neutral:neutral,Negative:negative" --out-dir data/processed

Note: `sentiment` is the human label of SAtour; `zeroshotlabelling` is a model's prediction
and must NOT be used as the target.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocess import clean_text
from .utils import save_json


def _norm_key(value) -> str:
    """'1', 1 and 1.0 should all be the same raw label."""
    s = str(value).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def _read_table(path, sep, text_col, label_col) -> pd.DataFrame:
    """Read a .csv or .xlsx file and keep only the text and label columns."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=sep, encoding="utf-8")
    df.columns = [str(c).strip() for c in df.columns]  # SAtour has no stray spaces, other files might
    return df[[text_col, label_col]]


def _split_stats(df: pd.DataFrame) -> dict:
    words = df["text"].str.split().str.len()
    return {
        "n": int(len(df)),
        "class_counts": {k: int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "words_mean": round(float(words.mean()), 1),
        "words_median": float(words.median()),
        "words_p95": float(words.quantile(0.95)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="one or more raw CSV / XLSX files")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--label-map", default=None, help='e.g. "1:positive,0:neutral,-1:negative"; unlisted labels are dropped')
    ap.add_argument("--sep", default=",")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--max-samples", type=int, default=None, help="keep a stratified subset of this size")
    ap.add_argument("--seed", type=int, default=42, help="seed of the split (keep it fixed for the whole project)")
    args = ap.parse_args()

    frames = [_read_table(p, args.sep, args.text_col, args.label_col) for p in args.input]
    df = pd.concat(frames, ignore_index=True)
    df.columns = ["text", "label"]
    n_raw = len(df)

    df = df.dropna()
    df["label"] = df["label"].map(_norm_key)
    if args.label_map:
        mapping = dict(item.split(":", 1) for item in args.label_map.split(","))
        mapping = {_norm_key(k): v.strip() for k, v in mapping.items()}
        df["label"] = df["label"].map(mapping)
        df = df.dropna(subset=["label"])

    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    n_clean = len(df)

    if args.max_samples and len(df) > args.max_samples:
        df, _ = train_test_split(df, train_size=args.max_samples, stratify=df["label"], random_state=args.seed)

    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=args.seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")

    labels = sorted(df["label"].unique())
    save_json({"labels": labels}, out / "labels.json")
    save_json(
        {
            "inputs": args.input,
            "split_seed": args.seed,
            "rows_in_raw_files": int(n_raw),
            "rows_after_cleaning_and_dedup": int(n_clean),
            "rows_used": int(len(df)),
            "labels": labels,
            "train": _split_stats(train),
            "val": _split_stats(val),
            "test": _split_stats(test),
        },
        out / "stats.json",
    )
    print(f"raw rows: {n_raw} | after cleaning/dedup: {n_clean} | used: {len(df)}")
    print(f"train/val/test = {len(train)}/{len(val)}/{len(test)} | labels = {labels}")
    print(f"written to {out}/")


if __name__ == "__main__":
    main()
