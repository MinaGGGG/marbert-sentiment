"""Fine-tune UBC-NLP/MARBERT on train.csv and select the best epoch on val.csv."""

import argparse
import json
import time

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.metrics import compute_metrics
from src.settings import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    EPOCHS,
    LABELS,
    LEARNING_RATE,
    MAX_LENGTH,
    METRICS_DIR,
    MODEL_NAME,
    TRAIN_CSV,
    VAL_CSV,
    set_seed,
)


class TweetDataset(Dataset):
    """Pre-tokenized tweets and integer labels."""

    def __init__(self, texts, labels, tokenizer, max_length: int) -> None:
        self.encodings = [
            tokenizer.encode(str(t), truncation=True, max_length=max_length, add_special_tokens=True)
            for t in texts
        ]
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.encodings[idx], self.labels[idx]


def make_collate_fn(pad_id: int):
    """Pad each batch to its longest sequence to save GPU memory."""

    def collate_batch(batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.zeros(len(batch), dtype=torch.long)
        for i, (ids, label) in enumerate(batch):
            seq_len = len(ids)
            input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            labels[i] = label
        return input_ids, attention_mask, labels

    return collate_batch


def evaluate(model, loader, device):
    """Run validation pass and return loss, metrics, predictions, and probabilities."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = probs.argmax(dim=-1)

            batch_n = labels.size(0)
            total_loss += outputs.loss.item() * batch_n
            total_items += batch_n
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    val_loss = total_loss / total_items
    metrics = compute_metrics(all_labels, all_preds)
    return val_loss, metrics, all_preds, all_probs


def compute_rdrop_loss(logits1, logits2, labels, alpha: float, label_smoothing: float = 0.0):
    """Average CE (with optional label smoothing) over two passes plus symmetric KL."""
    ce_loss = 0.5 * (
        F.cross_entropy(logits1, labels, label_smoothing=label_smoothing)
        + F.cross_entropy(logits2, labels, label_smoothing=label_smoothing)
    )
    p1 = F.softmax(logits1, dim=-1)
    p2 = F.softmax(logits2, dim=-1)
    log_p1 = F.log_softmax(logits1, dim=-1)
    log_p2 = F.log_softmax(logits2, dim=-1)
    # F.kl_div(log_q, p) computes KL(p || q); average both directions for symmetry.
    kl_12 = F.kl_div(log_p2, p1, reduction="batchmean")
    kl_21 = F.kl_div(log_p1, p2, reduction="batchmean")
    return ce_loss + alpha * 0.5 * (kl_12 + kl_21)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune UBC-NLP/MARBERT.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--improved", action="store_true", help="Enable R-Drop + label smoothing.")
    parser.add_argument("--rdrop-alpha", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or ("marbert_improved" if args.improved else "marbert_original")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_ds = TweetDataset(train_df["text"], train_df["label"], tokenizer, args.max_length)
    val_ds = TweetDataset(val_df["text"], val_df["label"], tokenizer, args.max_length)

    collate_fn = make_collate_fn(pad_id)
    train_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    if args.dropout is not None:
        hf_config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
        hf_config.hidden_dropout_prob = args.dropout
        hf_config.attention_probs_dropout_prob = args.dropout
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, config=hf_config, use_kernels=False
        ).to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(LABELS), use_kernels=False
        ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / f"{run_name}_seed{args.seed}.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = {
        "model_type": "marbert_improved" if args.improved else "marbert_original",
        "model_name": MODEL_NAME,
        "improved": args.improved,
        "rdrop_alpha": args.rdrop_alpha if args.improved else 0.0,
        "label_smoothing": args.label_smoothing if args.improved else 0.0,
        "dropout": args.dropout if args.dropout is not None else float(model.config.hidden_dropout_prob),
        "num_labels": len(LABELS),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "epochs": args.epochs,
        "seed": args.seed,
    }

    history = []
    best_val_f1_pn = -1.0
    best_epoch = 0
    best_metrics = None
    best_preds = None
    best_probs = None

    start_time = time.time()
    num_batches = len(train_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        optimizer.zero_grad()

        for step, (input_ids, attention_mask, labels) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            if args.improved:
                out1 = model(input_ids=input_ids, attention_mask=attention_mask)
                out2 = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_rdrop_loss(
                    out1.logits, out2.logits, labels, args.rdrop_alpha, args.label_smoothing
                )
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaled_loss = loss / args.grad_accum
            scaled_loss.backward()

            if step % args.grad_accum == 0 or step == num_batches:
                optimizer.step()
                optimizer.zero_grad()

            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            total_items += batch_n

        train_loss = total_loss / total_items
        val_loss, val_metrics, val_preds, val_probs = evaluate(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_pn": val_metrics["f1_pn"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["f1_pn"] > best_val_f1_pn:
            best_val_f1_pn = val_metrics["f1_pn"]
            best_epoch = epoch
            best_metrics = val_metrics
            best_preds = val_preds
            best_probs = val_probs
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "best_epoch": best_epoch,
                    "best_val_f1_pn": best_val_f1_pn,
                },
                ckpt_path,
            )

        print(
            f"[{run_name} seed={args.seed}] Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_f1_pn={val_metrics['f1_pn']:.4f}"
        )

    train_time_sec = time.time() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    history_path = METRICS_DIR / f"{run_name}_seed{args.seed}_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    val_preds_df = pd.DataFrame(
        {
            "text": val_df["text"],
            "true_label": val_df["label"],
            "pred_label": best_preds,
            "prob_neg": [p[0] for p in best_probs],
            "prob_neu": [p[1] for p in best_probs],
            "prob_pos": [p[2] for p in best_probs],
        }
    )
    val_preds_df.to_csv(METRICS_DIR / f"{run_name}_seed{args.seed}_val_preds.csv", index=False)

    val_summary = {
        "run_name": run_name,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "val_metrics": best_metrics,
        "config": config,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_time_sec": round(train_time_sec, 2),
    }
    with open(METRICS_DIR / f"{run_name}_seed{args.seed}_val.json", "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    print(
        f"Done [{run_name} seed={args.seed}] best_epoch={best_epoch} | "
        f"best_val_f1_pn={best_val_f1_pn:.4f} | peak_vram={peak_vram_mb:.1f} MB | "
        f"time={train_time_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
