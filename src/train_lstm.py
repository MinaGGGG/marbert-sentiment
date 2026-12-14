"""Train a simple one-layer LSTM baseline on train.csv and select best epoch on val.csv."""

import argparse
import json
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from src.metrics import compute_metrics
from src.settings import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    EPOCHS,
    LABELS,
    MAX_LENGTH,
    METRICS_DIR,
    MODEL_NAME,
    TRAIN_CSV,
    VAL_CSV,
    set_seed,
)


class TweetDataset(Dataset):
    """Tokenized tweets and integer labels."""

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


class LSTMClassifier(nn.Module):
    """Embedding layer, one LSTM layer, dropout, and linear classifier (no pretrained weights)."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_labels: int, dropout: float, pad_id: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        out = self.dropout(hidden[-1])
        return self.classifier(out)


def make_collate_fn(pad_id: int):
    """Pad each batch to its longest sequence to save memory."""

    def collate_batch(batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        lengths = torch.zeros(len(batch), dtype=torch.long)
        labels = torch.zeros(len(batch), dtype=torch.long)
        for i, (ids, label) in enumerate(batch):
            seq_len = len(ids)
            input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
            lengths[i] = seq_len
            labels[i] = label
        return input_ids, lengths, labels

    return collate_batch


def evaluate(model, loader, criterion, device):
    """Run validation pass and return loss, predictions, labels, and class probabilities."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)

            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            total_items += batch_n
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    val_loss = total_loss / total_items
    metrics = compute_metrics(all_labels, all_preds)
    return val_loss, metrics, all_preds, all_probs


def parse_args():
    parser = argparse.ArgumentParser(description="Train one-layer LSTM baseline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--run-name", type=str, default="lstm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    # Reuse MARBERT's tokenizer only for converting text into token IDs (no pretrained weights).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_ds = TweetDataset(train_df["text"], train_df["label"], tokenizer, MAX_LENGTH)
    val_ds = TweetDataset(val_df["text"], val_df["label"], tokenizer, MAX_LENGTH)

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

    model = LSTMClassifier(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_labels=len(LABELS),
        dropout=args.dropout,
        pad_id=pad_id,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / f"{args.run_name}_seed{args.seed}.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = {
        "model_type": "lstm_baseline",
        "vocab_size": int(tokenizer.vocab_size),
        "pad_id": int(pad_id),
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": 1,
        "dropout": args.dropout,
        "num_labels": len(LABELS),
        "max_length": MAX_LENGTH,
        "batch_size": args.batch_size,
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
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0

        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            total_items += batch_n

        train_loss = total_loss / total_items
        val_loss, val_metrics, val_preds, val_probs = evaluate(model, val_loader, criterion, device)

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
            f"[{args.run_name} seed={args.seed}] Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_f1_pn={val_metrics['f1_pn']:.4f}"
        )

    train_time_sec = time.time() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    history_path = METRICS_DIR / f"{args.run_name}_seed{args.seed}_history.csv"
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
    val_preds_df.to_csv(METRICS_DIR / f"{args.run_name}_seed{args.seed}_val_preds.csv", index=False)

    val_summary = {
        "run_name": args.run_name,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "val_metrics": best_metrics,
        "config": config,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_time_sec": round(train_time_sec, 2),
    }
    with open(METRICS_DIR / f"{args.run_name}_seed{args.seed}_val.json", "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    print(
        f"Done [{args.run_name} seed={args.seed}] best_epoch={best_epoch} | "
        f"best_val_f1_pn={best_val_f1_pn:.4f} | peak_vram={peak_vram_mb:.1f} MB | "
        f"time={train_time_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
