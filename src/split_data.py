"""Deduplicate, preprocess, and create stratified 70/15/15 train/val/test CSV splits."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import clean_tweet, count_preprocessing_changes
from src.settings import (
    LABELS,
    LABEL_TO_ID,
    METRICS_DIR,
    RAW_XLSX,
    SPLIT_SEED,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)


def _class_counts(df: pd.DataFrame) -> dict:
    counts = df["sentiment"].value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def _word_length_stats(texts) -> dict:
    lengths = sorted(len(str(t).split()) for t in texts)
    arr = np.array(lengths, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def main() -> None:
    df = pd.read_excel(RAW_XLSX)
    required = {"text", "sentiment"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    if df["text"].isna().any() or df["sentiment"].isna().any():
        raise ValueError("Dataset contains missing values in 'text' or 'sentiment'.")

    raw_rows = len(df)
    raw_class_counts = _class_counts(df)

    # Check whether any duplicate text carries conflicting labels before dropping duplicates.
    grouped_labels = df.groupby("text")["sentiment"].nunique()
    conflicts = grouped_labels[grouped_labels > 1]
    if len(conflicts) > 0:
        raise ValueError(f"Found {len(conflicts)} duplicate texts with conflicting labels.")

    df_unique = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    duplicate_rows = raw_rows - len(df_unique)
    unique_class_counts = _class_counts(df_unique)

    # Optional full-file zero-shot reference accuracy (column is never placed into split CSVs).
    zs_ref = {}
    if "zeroshotlabelling" in df.columns:
        zs_all = (df["zeroshotlabelling"].astype(str).str.strip() == df["sentiment"].astype(str).str.strip()).mean()
        zs_uniq = (
            df_unique["zeroshotlabelling"].astype(str).str.strip()
            == df_unique["sentiment"].astype(str).str.strip()
        ).mean()
        zs_ref = {
            "full_file_2293_accuracy": float(zs_all),
            "unique_2283_accuracy": float(zs_uniq),
        }

    # Count paper preprocessing rule matches before applying clean_tweet.
    preproc_changes = count_preprocessing_changes(df_unique["text"])
    df_unique["text"] = df_unique["text"].map(clean_tweet)
    df_unique["label"] = df_unique["sentiment"].map(LABEL_TO_ID)
    if df_unique["label"].isna().any():
        raise ValueError("Found unexpected sentiment label outside Negative/Neutral/Positive.")

    # Exclude the zero-shot columns physically from all split CSVs.
    clean_df = df_unique[["text", "sentiment", "label"]].copy()

    # Stratified 70% train, 15% val, 15% test split done once with a fixed seed.
    train_df, temp_df = train_test_split(
        clean_df,
        test_size=0.30,
        stratify=clean_df["label"],
        random_state=SPLIT_SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=SPLIT_SEED,
    )

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    if (train_texts & val_texts) or (train_texts & test_texts) or (val_texts & test_texts):
        raise AssertionError("Text overlap detected across train/val/test splits.")

    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")
    val_df.to_csv(VAL_CSV, index=False, encoding="utf-8")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8")

    summary = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicate_rows,
        "unique_rows": len(clean_df),
        "raw_class_counts": raw_class_counts,
        "unique_class_counts": unique_class_counts,
        "word_length_stats_unique": _word_length_stats(clean_df["text"]),
        "preprocessing_changes": preproc_changes,
        "zero_shot_reference": zs_ref,
        "split_seed": SPLIT_SEED,
        "splits": {
            "train": {"total": len(train_df), "class_counts": _class_counts(train_df)},
            "val": {"total": len(val_df), "class_counts": _class_counts(val_df)},
            "test": {"total": len(test_df), "class_counts": _class_counts(test_df)},
        },
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = METRICS_DIR / "data_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Raw rows: {raw_rows} | Duplicates removed: {duplicate_rows} | Unique rows: {len(clean_df)}")
    print(f"Preprocessing rule matches: {preproc_changes}")
    print(f"Train: {len(train_df)} -> {_class_counts(train_df)}")
    print(f"Val:   {len(val_df)} -> {_class_counts(val_df)}")
    print(f"Test:  {len(test_df)} -> {_class_counts(test_df)}")
    print(f"Saved splits to {TRAIN_CSV.parent} and summary to {summary_path}")


if __name__ == "__main__":
    main()
