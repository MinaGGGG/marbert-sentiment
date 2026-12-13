import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.metrics import compute_metrics, plot_confusion_matrix, plot_training_curves
from src.models import LSTMClassifier
from src.utils import DEFAULT_SEED, get_device, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]:
    """Build word-to-id vocabulary strictly from training texts."""
    counter: Counter = Counter()
    for t in texts:
        counter.update(str(t).split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in sorted(counter.items()):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


class TextSequenceDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int = 128):
        self.samples: list[tuple[list[int], int]] = []
        unk_id = vocab["<UNK>"]
        for text, label in zip(texts, labels):
            tokens = [vocab.get(tok, unk_id) for tok in str(text).split()[:max_len]]
            if not tokens:
                tokens = [unk_id]
            self.samples.append((tokens, int(label)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


def collate_sequences(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    for i, (seq, _) in enumerate(batch):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return input_ids, lengths, labels


@torch.no_grad()
def evaluate_lstm(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    y_true, y_pred = [], []

    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total_examples += labels.size(0)

        preds = logits.argmax(dim=-1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_examples, 1)
    metrics = compute_metrics(y_true, y_pred)
    return avg_loss, metrics


def train_baseline(
    seed: int = DEFAULT_SEED,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.3,
    min_freq: int = 2,
    max_len: int = 128,
) -> dict:
    set_seed(seed)
    device = get_device()

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    vocab = build_vocab(train_df["clean_text"].tolist(), min_freq=min_freq)

    train_ds = TextSequenceDataset(train_df["clean_text"].tolist(), train_df["label"].tolist(), vocab, max_len)
    val_ds = TextSequenceDataset(val_df["clean_text"].tolist(), val_df["label"].tolist(), vocab, max_len)
    test_ds = TextSequenceDataset(test_df["clean_text"].tolist(), test_df["label"].tolist(), vocab, max_len)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)

    model = LSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=3,
        dropout=dropout,
        pad_idx=0,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    ckpt_path = CKPT_DIR / "baseline_lstm" / f"best_seed{seed}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        train_true, train_pred = [], []

        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)
            train_true.extend(labels.cpu().tolist())
            train_pred.extend(logits.argmax(dim=-1).cpu().tolist())

        train_loss = total_loss / max(total_examples, 1)
        train_metrics = compute_metrics(train_true, train_pred)
        val_loss, val_metrics = evaluate_lstm(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_macro_f1": train_metrics["macro_f1"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_f1_pn": val_metrics["f1_pn"],
                "val_acc": val_metrics["accuracy"],
            }
        )

        if (val_metrics["macro_f1"] > best_val_f1) or (
            val_metrics["macro_f1"] == best_val_f1 and val_loss < best_val_loss
        ):
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab,
                    "config": {
                        "vocab_size": len(vocab),
                        "embed_dim": embed_dim,
                        "hidden_dim": hidden_dim,
                        "dropout": dropout,
                        "max_len": max_len,
                        "min_freq": min_freq,
                    },
                },
                ckpt_path,
            )

        print(
            f"[Baseline LSTM | Epoch {epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_f1_pn={val_metrics['f1_pn']:.4f}"
        )

    # Load best validation checkpoint and evaluate once on test set
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    val_loss_best, val_metrics_best = evaluate_lstm(model, val_loader, criterion, device)
    test_loss, test_metrics = evaluate_lstm(model, test_loader, criterion, device)

    num_params = sum(p.numel() for p in model.parameters())
    result = {
        "model": "Baseline_1Layer_LSTM",
        "seed": seed,
        "device": str(device),
        "num_parameters": int(num_params),
        "vocab_size": len(vocab),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "min_freq": min_freq,
            "max_len": max_len,
        },
        "best_epoch": best_epoch,
        "val_loss": val_loss_best,
        "val_metrics": val_metrics_best,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RUNS_DIR / f"baseline_lstm_seed{seed}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    plot_training_curves(
        history,
        title="Baseline 1-Layer LSTM",
        save_path=RESULTS_DIR / "plots" / f"baseline_lstm_seed{seed}_curves.png",
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        title=f"Baseline 1-Layer LSTM (Test Acc={test_metrics['accuracy']:.3f})",
        save_path=RESULTS_DIR / "plots" / f"baseline_lstm_seed{seed}_cm.png",
    )

    print("\n=== Baseline 1-Layer LSTM Test Results ===")
    print(f"Best epoch (on val): {best_epoch}")
    print(
        f"Test Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Test F1^PN: {test_metrics['f1_pn']:.4f} | "
        f"Test Macro F1: {test_metrics['macro_f1']:.4f}"
    )
    print(test_metrics["classification_report"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline 1-layer LSTM on SAtour.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train_baseline(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
