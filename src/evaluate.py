"""One-time evaluation of all frozen best checkpoints on data/test.csv."""

import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.metrics import compute_metrics
from src.preprocess import clean_tweet
from src.settings import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    LABELS,
    LABEL_TO_ID,
    MAX_LENGTH,
    METRICS_DIR,
    MODEL_NAME,
    RAW_XLSX,
    TEST_CSV,
    TRAIN_SEEDS,
)
from src.train_lstm import LSTMClassifier, TweetDataset as LSTMTweetDataset, make_collate_fn as lstm_collate
from src.train_marbert import TweetDataset as MARBERTTweetDataset, make_collate_fn as marbert_collate


def evaluate_lstm_checkpoint(ckpt_path, test_ds, collate_fn, device):
    """Load one LSTM checkpoint and return test loss, metrics, preds, and probabilities."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = LSTMClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        pad_id=cfg["pad_id"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)
    criterion = nn.CrossEntropyLoss()
    total_loss, total_items = 0.0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            input_ids, lengths, labels = input_ids.to(device), lengths.to(device), labels.to(device)
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            n = labels.size(0)
            total_loss += loss.item() * n
            total_items += n
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    return total_loss / total_items, metrics, all_preds, all_probs, ckpt["best_epoch"]


def evaluate_marbert_checkpoint(ckpt_path, test_ds, collate_fn, device):
    """Load one MARBERT checkpoint and return test loss, metrics, preds, and probabilities."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    hf_config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
    model = AutoModelForSequenceClassification.from_config(hf_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)
    total_loss, total_items = 0.0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = probs.argmax(dim=-1)
            n = labels.size(0)
            total_loss += outputs.loss.item() * n
            total_items += n
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return total_loss / total_items, metrics, all_preds, all_probs, ckpt["best_epoch"]


def _mean_std(values):
    arr = np.array(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}


def evaluate_group(run_name: str, display_name: str, is_lstm: bool, test_df, test_ds, collate_fn, device):
    """Evaluate all 3 seeds of a model group on test_df and aggregate statistics."""
    per_seed = []
    preds_by_seed = []

    for seed in TRAIN_SEEDS:
        ckpt_path = CHECKPOINTS_DIR / f"{run_name}_seed{seed}.pt"
        if is_lstm:
            test_loss, metrics, preds, probs, best_epoch = evaluate_lstm_checkpoint(
                ckpt_path, test_ds, collate_fn, device
            )
        else:
            test_loss, metrics, preds, probs, best_epoch = evaluate_marbert_checkpoint(
                ckpt_path, test_ds, collate_fn, device
            )

        probs_arr = np.array(probs)
        true_arr = np.array(test_df["label"].tolist())
        pred_arr = np.array(preds)
        wrong_mask = true_arr != pred_arr
        max_probs = probs_arr.max(axis=1)
        err_conf = float(max_probs[wrong_mask].mean()) if wrong_mask.any() else 0.0
        hi_err = int((max_probs[wrong_mask] > 0.90).sum())

        preds_df = pd.DataFrame(
            {
                "text": test_df["text"],
                "true_label": test_df["label"],
                "pred_label": preds,
                "prob_neg": probs_arr[:, 0],
                "prob_neu": probs_arr[:, 1],
                "prob_pos": probs_arr[:, 2],
            }
        )
        preds_df.to_csv(METRICS_DIR / f"{run_name}_seed{seed}_test_preds.csv", index=False)

        preds_by_seed.append(pred_arr)
        per_seed.append(
            {
                "seed": seed,
                "best_epoch": int(best_epoch),
                "test_loss": float(test_loss),
                "mean_error_confidence": err_conf,
                "high_conf_errors_gt_090": hi_err,
                "total_errors": int(wrong_mask.sum()),
                "metrics": metrics,
            }
        )

    disagree = int(((preds_by_seed[0] != preds_by_seed[1]) | (preds_by_seed[0] != preds_by_seed[2])).sum())
    cms = np.array([s["metrics"]["confusion_matrix"] for s in per_seed], dtype=np.float64)

    per_class_agg = {}
    for c in LABELS:
        per_class_agg[c] = {
            "precision": _mean_std([s["metrics"]["per_class"][c]["precision"] for s in per_seed]),
            "recall": _mean_std([s["metrics"]["per_class"][c]["recall"] for s in per_seed]),
            "f1": _mean_std([s["metrics"]["per_class"][c]["f1"] for s in per_seed]),
            "support": int(per_seed[0]["metrics"]["per_class"][c]["support"]),
        }

    return {
        "run_name": run_name,
        "display_name": display_name,
        "per_seed": per_seed,
        "summary": {
            "accuracy": _mean_std([s["metrics"]["accuracy"] for s in per_seed]),
            "f1_pn": _mean_std([s["metrics"]["f1_pn"] for s in per_seed]),
            "macro_f1": _mean_std([s["metrics"]["macro_f1"] for s in per_seed]),
            "test_loss": _mean_std([s["test_loss"] for s in per_seed]),
            "mean_error_confidence": _mean_std([s["mean_error_confidence"] for s in per_seed]),
            "high_conf_errors_gt_090": _mean_std([s["high_conf_errors_gt_090"] for s in per_seed]),
            "per_class": per_class_agg,
            "mean_confusion_matrix": cms.mean(axis=0).tolist(),
            "sum_confusion_matrix": cms.sum(axis=0).astype(int).tolist(),
            "seed_disagreement_count": disagree,
            "test_size": len(test_df),
        },
    }


def compute_zero_shot_test_reference(test_df):
    """Score the raw file's zeroshotlabelling column on test.csv as a non-baseline reference."""
    raw_df = pd.read_excel(RAW_XLSX)
    raw_df["clean_text"] = raw_df["text"].map(clean_tweet)
    first_unique = raw_df.drop_duplicates(subset=["clean_text"], keep="first")
    lookup = dict(
        zip(
            first_unique["clean_text"],
            first_unique["zeroshotlabelling"].astype(str).str.strip().map(LABEL_TO_ID),
        )
    )
    zs_preds = [int(lookup[t]) for t in test_df["text"]]
    y_true = [int(y) for y in test_df["label"]]
    return compute_metrics(y_true, zs_preds)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(TEST_CSV)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    lstm_ds = LSTMTweetDataset(test_df["text"], test_df["label"], tokenizer, MAX_LENGTH)
    marbert_ds = MARBERTTweetDataset(test_df["text"], test_df["label"], tokenizer, MAX_LENGTH)
    lstm_col = lstm_collate(pad_id)
    marbert_col = marbert_collate(pad_id)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    main_groups = [
        ("lstm", "LSTM Baseline", True, lstm_ds, lstm_col),
        ("marbert_original", "Original MARBERT", False, marbert_ds, marbert_col),
        ("marbert_improved", "Improved MARBERT", False, marbert_ds, marbert_col),
    ]

    main_results = {}
    for run_name, display_name, is_lstm, ds, col in main_groups:
        main_results[run_name] = evaluate_group(run_name, display_name, is_lstm, test_df, ds, col, device)

    ablation_results = {
        "marbert_rdrop_only": evaluate_group(
            "marbert_rdrop_only", "R-Drop Only (ablation)", False, test_df, marbert_ds, marbert_col, device
        )
    }
    zs_ref = compute_zero_shot_test_reference(test_df)

    payload = {
        "main_models": main_results,
        "ablation": ablation_results,
        "zero_shot_reference_not_baseline": zs_ref,
    }
    with open(METRICS_DIR / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rows = []
    for run_name in ["lstm", "marbert_original", "marbert_improved"]:
        res = main_results[run_name]
        s = res["summary"]
        rows.append(
            {
                "model": res["display_name"],
                "accuracy_mean": s["accuracy"]["mean"],
                "accuracy_std": s["accuracy"]["std"],
                "f1_pn_mean": s["f1_pn"]["mean"],
                "f1_pn_std": s["f1_pn"]["std"],
                "macro_f1_mean": s["macro_f1"]["mean"],
                "macro_f1_std": s["macro_f1"]["std"],
                "neg_f1_mean": s["per_class"]["Negative"]["f1"]["mean"],
                "neg_f1_std": s["per_class"]["Negative"]["f1"]["std"],
                "neu_f1_mean": s["per_class"]["Neutral"]["f1"]["mean"],
                "neu_f1_std": s["per_class"]["Neutral"]["f1"]["std"],
                "pos_f1_mean": s["per_class"]["Positive"]["f1"]["mean"],
                "pos_f1_std": s["per_class"]["Positive"]["f1"]["std"],
                "test_loss_mean": s["test_loss"]["mean"],
                "test_loss_std": s["test_loss"]["std"],
            }
        )
    pd.DataFrame(rows).to_csv(METRICS_DIR / "test_summary.csv", index=False)

    print("\n=== ONE-TIME TEST SET RESULTS (n=343, 3 seeds mean ± std) ===")
    for run_name, res in list(main_results.items()) + list(ablation_results.items()):
        s = res["summary"]
        print(
            f"{res['display_name']:24s} | Acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f} | "
            f"F1-PN={s['f1_pn']['mean']:.4f}±{s['f1_pn']['std']:.4f} | "
            f"MacroF1={s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f} | "
            f"Loss={s['test_loss']['mean']:.4f} | ErrConf={s['mean_error_confidence']['mean']:.4f}"
        )
    print(
        f"{'Zero-shot ref (not base)':24s} | Acc={zs_ref['accuracy']:.4f} | "
        f"F1-PN={zs_ref['f1_pn']:.4f} | MacroF1={zs_ref['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
