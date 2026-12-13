import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from src.metrics import compute_metrics
from src.utils import (
    CLASS_NAMES,
    DEFAULT_SEED,
    LABEL2ID,
    preprocess_arabic_text,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = (
    PROJECT_ROOT / "datasets" / "raw" / "SAtour with zero-shot_Prediction.xlsx"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def prepare_dataset(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict:
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(input_path)
    raw_rows = len(df)

    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    if "zeroshotlabelling" in df.columns:
        df["zeroshotlabelling"] = df["zeroshotlabelling"].astype(str).str.strip()

    # Drop empty rows
    df = df[df["text"].str.len() > 0].copy()

    # Validate labels
    unknown_labels = set(df["sentiment"].unique()) - set(LABEL2ID.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected sentiment labels found: {unknown_labels}")

    df["label"] = df["sentiment"].map(LABEL2ID)
    df["clean_text"] = df["text"].apply(preprocess_arabic_text)

    # Deduplicate on clean_text to prevent leakage across splits
    before_dedup = len(df)
    conflict_counts = df.groupby("clean_text")["label"].nunique()
    conflicting_texts = int((conflict_counts > 1).sum())
    df = df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Stratified 80 / 10 / 10 split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )

    cols_to_save = ["text", "clean_text", "sentiment", "label"]
    if "zeroshotlabelling" in df.columns:
        cols_to_save.append("zeroshotlabelling")

    train_df = train_df[cols_to_save].reset_index(drop=True)
    val_df = val_df[cols_to_save].reset_index(drop=True)
    test_df = test_df[cols_to_save].reset_index(drop=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    word_lengths = df["clean_text"].str.split().str.len()

    # Evaluate the pre-existing zero-shot column on the test split as an external reference
    zs_test_metrics = None
    if "zeroshotlabelling" in test_df.columns and set(
        test_df["zeroshotlabelling"]
    ).issubset(LABEL2ID.keys()):
        zs_preds = test_df["zeroshotlabelling"].map(LABEL2ID).tolist()
        zs_test_metrics = compute_metrics(test_df["label"].tolist(), zs_preds)

    def split_counts(split_df: pd.DataFrame) -> dict:
        vc = split_df["sentiment"].value_counts().to_dict()
        return {name: int(vc.get(name, 0)) for name in CLASS_NAMES}

    summary = {
        "raw_rows": int(raw_rows),
        "duplicates_removed": int(duplicates_removed),
        "conflicting_label_duplicates": conflicting_texts,
        "unique_samples": len(df),
        "seed": int(seed),
        "splits": {
            "train": {"total": len(train_df), "classes": split_counts(train_df)},
            "val": {"total": len(val_df), "classes": split_counts(val_df)},
            "test": {"total": len(test_df), "classes": split_counts(test_df)},
        },
        "word_length_stats": {
            "min": int(word_lengths.min()),
            "median": float(word_lengths.median()),
            "mean": float(round(word_lengths.mean(), 2)),
            "p95": float(word_lengths.quantile(0.95)),
            "max": int(word_lengths.max()),
        },
        "preexisting_zeroshot_on_test": (
            {
                "accuracy": zs_test_metrics["accuracy"],
                "f1_pn": zs_test_metrics["f1_pn"],
                "macro_f1": zs_test_metrics["macro_f1"],
            }
            if zs_test_metrics
            else None
        ),
    }

    with open(RESULTS_DIR / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save EDA plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    split_names = ["train", "val", "test"]
    x = range(len(CLASS_NAMES))
    width = 0.25
    for idx, sp_name in enumerate(split_names):
        counts = [summary["splits"][sp_name]["classes"][c] for c in CLASS_NAMES]
        axes[0].bar(
            [p + idx * width for p in x],
            counts,
            width=width,
            label=f"{sp_name.capitalize()} (n={summary['splits'][sp_name]['total']})",
        )
    axes[0].set_xticks([p + width for p in x])
    axes[0].set_xticklabels(CLASS_NAMES)
    axes[0].set_title("Class Distribution Across Stratified 80/10/10 Splits")
    axes[0].set_ylabel("Number of Tweets")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].hist(word_lengths, bins=25, color="#2b6cb0", edgecolor="white", alpha=0.85)
    axes[1].axvline(
        word_lengths.mean(),
        color="#e53e3e",
        linestyle="--",
        label=f"Mean = {word_lengths.mean():.1f} words",
    )
    axes[1].set_title("Tweet Word Count Distribution (Deduplicated)")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "dataset_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SAtour dataset splits.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    prepare_dataset(args.input, args.out_dir, args.seed)
