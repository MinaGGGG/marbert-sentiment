"""Train and evaluate MARBERT (paper reproduction) and Improved MARBERT (bonus)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from src.metrics import compute_metrics, plot_confusion_matrix, plot_training_curves
from src.models import ImprovedMARBERTClassifier, MARBERTClassifier
from src.utils import DEFAULT_SEED, MULTI_SEEDS, get_device, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


class TweetTransformerDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def build_optimizer_grouped_params(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    llrd: float = 1.0,
) -> List[Dict]:
    """Build parameter groups with optional weight decay exclusion and LLRD."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")

    if llrd >= 1.0 or not hasattr(model, "encoder") or not hasattr(model.encoder, "encoder"):
        decay_params, nodecay_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(nd in name for nd in no_decay):
                nodecay_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": weight_decay, "lr": lr},
            {"params": nodecay_params, "weight_decay": 0.0, "lr": lr},
        ]

    # Layer-wise Learning Rate Decay (LLRD)
    num_layers = model.config.num_hidden_layers
    groups = []
    # Head gets 2x base lr (or base lr for stability; use 2x capped gently)
    head_lr = lr * 2.0
    assigned = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        if not name.startswith("encoder."):
            groups.append({"params": [param], "weight_decay": wd, "lr": head_lr})
            assigned.add(name)
        elif "embeddings" in name:
            layer_lr = lr * (llrd ** (num_layers + 1))
            groups.append({"params": [param], "weight_decay": wd, "lr": layer_lr})
            assigned.add(name)
        elif "encoder.encoder.layer." in name:
            layer_idx = int(name.split("encoder.encoder.layer.")[1].split(".")[0])
            layer_lr = lr * (llrd ** (num_layers - layer_idx))
            groups.append({"params": [param], "weight_decay": wd, "lr": layer_lr})
            assigned.add(name)
        else:
            groups.append({"params": [param], "weight_decay": wd, "lr": lr})
            assigned.add(name)
    return groups


@torch.no_grad()
def evaluate_transformer(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    y_true, y_pred = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_examples += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().tolist())

    avg_loss = total_loss / max(total_examples, 1)
    return avg_loss, compute_metrics(y_true, y_pred)


def run_training(
    mode: str = "paper",
    seed: int = DEFAULT_SEED,
    model_name: str = "UBC-NLP/MARBERT",
    variant: str = "layer_pool_msd",
    epochs: int = 25,
    batch_size: int = 32,
    grad_accum: int = 1,
    max_length: int = 256,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    warmup_ratio: Optional[float] = None,
    scheduler_type: Optional[str] = None,
    label_smoothing: Optional[float] = None,
    llrd: float = 1.0,
    msd_dropout: float = 0.3,
    skip_test: bool = False,
    run_tag: Optional[str] = None,
) -> dict:
    set_seed(seed)
    device = get_device()
    use_amp = device.type == "cuda"

    if mode == "paper":
        lr = 2e-6 if lr is None else lr
        weight_decay = 0.0 if weight_decay is None else weight_decay
        warmup_ratio = 0.0 if warmup_ratio is None else warmup_ratio
        scheduler_type = "constant" if scheduler_type is None else scheduler_type
        label_smoothing = 0.0 if label_smoothing is None else label_smoothing
        tag = run_tag or "paper_marbert"
    elif mode == "improved":
        lr = 2e-5 if lr is None else lr
        weight_decay = 0.01 if weight_decay is None else weight_decay
        warmup_ratio = 0.1 if warmup_ratio is None else warmup_ratio
        scheduler_type = "cosine" if scheduler_type is None else scheduler_type
        label_smoothing = 0.05 if label_smoothing is None else label_smoothing
        tag = run_tag or f"improved_marbert_{variant}"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)

    train_ds = TweetTransformerDataset(
        train_df["clean_text"].tolist(), train_df["label"].tolist(), tokenizer, max_length=max_length
    )
    val_ds = TweetTransformerDataset(
        val_df["clean_text"].tolist(), val_df["label"].tolist(), tokenizer, max_length=max_length
    )
    test_ds = TweetTransformerDataset(
        test_df["clean_text"].tolist(), test_df["label"].tolist(), tokenizer, max_length=max_length
    )

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    if mode == "paper":
        model = MARBERTClassifier(model_name=model_name, num_classes=3)
    else:
        model = ImprovedMARBERTClassifier(
            model_name=model_name,
            num_classes=3,
            variant=variant,
            msd_dropout=msd_dropout,
        )
    model = model.to(device)

    eval_criterion = nn.CrossEntropyLoss()
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if mode == "paper":
        # Section 3.4 specifies Adam optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        grouped = build_optimizer_grouped_params(model, lr=lr, weight_decay=weight_decay, llrd=llrd)
        optimizer = torch.optim.AdamW(grouped, lr=lr)

    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = None
    if scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    elif scheduler_type == "linear":
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = CKPT_DIR / tag / f"best_seed{seed}.pt"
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
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = train_criterion(logits, labels)

            scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)
            train_true.extend(labels.cpu().tolist())
            train_pred.extend(logits.detach().argmax(dim=-1).cpu().tolist())

        train_loss = total_loss / max(total_examples, 1)
        train_metrics = compute_metrics(train_true, train_pred)
        val_loss, val_metrics = evaluate_transformer(model, val_loader, eval_criterion, device, use_amp)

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
                    "mode": mode,
                    "variant": variant if mode == "improved" else "paper",
                    "model_name": model_name,
                    "max_length": max_length,
                    "msd_dropout": msd_dropout,
                },
                ckpt_path,
            )

        print(
            f"[{tag} | seed={seed} | Epoch {epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_f1_pn={val_metrics['f1_pn']:.4f}",
            flush=True,
        )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    val_loss_best, val_metrics_best = evaluate_transformer(model, val_loader, eval_criterion, device, use_amp)

    test_loss = None
    test_metrics = None
    if not skip_test:
        test_loss, test_metrics = evaluate_transformer(model, test_loader, eval_criterion, device, use_amp)

    num_params = sum(p.numel() for p in model.parameters())
    result = {
        "model": tag,
        "mode": mode,
        "variant": variant if mode == "improved" else "paper",
        "backbone": model_name,
        "seed": seed,
        "device": str(device),
        "num_parameters": int(num_params),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "max_length": max_length,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "scheduler": scheduler_type,
            "label_smoothing": label_smoothing,
            "llrd": llrd,
            "msd_dropout": msd_dropout if mode == "improved" else None,
        },
        "best_epoch": best_epoch,
        "val_loss": val_loss_best,
        "val_metrics": val_metrics_best,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RUNS_DIR / f"{tag}_seed{seed}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    plot_training_curves(
        history,
        title=f"{tag} (seed={seed})",
        save_path=RESULTS_DIR / "plots" / f"{tag}_seed{seed}_curves.png",
    )
    if test_metrics is not None:
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            title=f"{tag} seed={seed} (Test Acc={test_metrics['accuracy']:.3f})",
            save_path=RESULTS_DIR / "plots" / f"{tag}_seed{seed}_cm.png",
        )

    print(f"\n=== {tag} (seed={seed}) Summary ===")
    print(f"Best epoch (on val): {best_epoch}")
    print(
        f"Val Accuracy: {val_metrics_best['accuracy']:.4f} | "
        f"Val F1^PN: {val_metrics_best['f1_pn']:.4f} | "
        f"Val Macro F1: {val_metrics_best['macro_f1']:.4f}"
    )
    if test_metrics is not None:
        print(
            f"Test Accuracy: {test_metrics['accuracy']:.4f} | "
            f"Test F1^PN: {test_metrics['f1_pn']:.4f} | "
            f"Test Macro F1: {test_metrics['macro_f1']:.4f}"
        )
        print(test_metrics["classification_report"])

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Paper MARBERT or Improved MARBERT.")
    parser.add_argument("--mode", choices=["paper", "improved"], default="paper")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Run multiple seeds sequentially.")
    parser.add_argument("--model-name", type=str, default="UBC-NLP/MARBERT")
    parser.add_argument("--variant", choices=["layer_pool_msd", "bilstm_msd"], default="layer_pool_msd")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--scheduler", choices=["constant", "cosine", "linear"], default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--llrd", type=float, default=1.0)
    parser.add_argument("--msd-dropout", type=float, default=0.3)
    parser.add_argument("--skip-test", action="store_true", help="Validate only; do not touch test set.")
    parser.add_argument("--run-tag", type=str, default=None)
    args = parser.parse_args()

    seed_list = args.seeds if args.seeds is not None else [args.seed]
    for s in seed_list:
        run_training(
            mode=args.mode,
            seed=s,
            model_name=args.model_name,
            variant=args.variant,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            scheduler_type=args.scheduler,
            label_smoothing=args.label_smoothing,
            llrd=args.llrd,
            msd_dropout=args.msd_dropout,
            skip_test=args.skip_test,
            run_tag=args.run_tag,
        )
