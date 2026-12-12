"""Train the simple baseline (embedding -> one BiLSTM layer -> linear) on the SAME split as MARBERT.

  python -m src.run_baseline --config configs/baseline_bilstm.yaml --seed 42

Outputs go to results/<data folder name>/baseline_bilstm/seed_<seed>/ .
"""
import argparse
from pathlib import Path

import torch

from .data import BiLSTMCollator, TextDataset, Vocab, load_labels, load_split, make_loader
from .engine import build_loss, run_and_report
from .models import BiLSTMClassifier
from .utils import get_device, load_config, save_json, set_seed


def forward_bilstm(model, batch):
    return model(batch["input_ids"], batch["lengths"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline_bilstm.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. --set hidden_size=64")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    data_dir = Path(args.data_dir or cfg["data_dir"])
    out_dir = Path(args.out_root) / data_dir.name / cfg["name"] / f"seed_{seed}"
    if (out_dir / "run_summary.json").exists() and not args.overwrite:
        print(f"already done: {out_dir}  (use --overwrite to repeat)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({**cfg, "seed": seed, "data_dir": str(data_dir)}, out_dir / "config.json")

    set_seed(seed)
    device = get_device()
    print(f"device: {device} | config: {cfg['name']} | seed: {seed} | data: {data_dir}")

    labels = load_labels(data_dir)
    train_x, train_y = load_split(data_dir, "train", labels, cfg.get("max_train_samples"))
    val_x, val_y = load_split(data_dir, "val", labels)
    vocab = Vocab.build(train_x, cfg.get("min_freq", 2), cfg.get("max_vocab", 50000))  # train split only
    collate = BiLSTMCollator(vocab, cfg["max_len"])
    bs, workers = cfg["batch_size"], cfg.get("num_workers", 0)
    train_loader = make_loader(TextDataset(train_x, train_y), collate, bs, True, seed, workers)
    val_loader = make_loader(TextDataset(val_x, val_y), collate, bs, False, seed, workers)
    test_loader, test_x = None, None
    if not args.no_test:
        test_x, test_y = load_split(data_dir, "test", labels)
        test_loader = make_loader(TextDataset(test_x, test_y), collate, bs, False, seed, workers)
    print(f"train {len(train_x)} | val {len(val_x)} | vocabulary {len(vocab)} words | classes {labels}")

    model = BiLSTMClassifier(len(vocab), len(labels), cfg["emb_dim"], cfg["hidden_size"], cfg["num_layers"], cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    loss_fn = build_loss(cfg, train_y, len(labels), device)

    summary = run_and_report(
        model=model, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
        forward=forward_bilstm, optimizer=optimizer, scheduler=None, loss_fn=loss_fn,
        cfg=cfg, device=device, labels=labels, out_dir=out_dir, seed=seed, test_texts=test_x,
        extra={"n_train": len(train_x), "n_val": len(val_x), "n_test": len(test_x) if test_x else None,
               "vocab_size": len(vocab), "n_parameters": sum(p.numel() for p in model.parameters())},
    )
    print(f"done in {summary['train_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
