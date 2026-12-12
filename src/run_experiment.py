"""Fine-tune MARBERT (or ARBERT) for sentiment classification - one run = one config + one seed.

Examples
  python -m src.run_experiment --config configs/paper.yaml --seed 42
  python -m src.run_experiment --config configs/v2_lr_schedule.yaml --seed 42 --no-test      # validation only
  python -m src.run_experiment --config configs/paper.yaml --set epochs=1 max_train_samples=500   # quick check

Outputs go to results/<data folder name>/<config name>/seed_<seed>/ .
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .data import TextDataset, TransformerCollator, load_labels, load_split, make_loader
from .engine import build_loss, build_scheduler, run_and_report
from .models import MarbertClassifier, make_param_groups
from .utils import get_device, load_config, save_json, set_seed


def forward_transformer(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="training seed (default: the config's seed)")
    ap.add_argument("--data-dir", default=None, help="folder with train/val/test.csv (default: the config's data_dir)")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--no-test", action="store_true", help="never touch the test split (screening runs)")
    ap.add_argument("--save-model", action="store_true", help="keep the best weights (needed by the demo app)")
    ap.add_argument("--overwrite", action="store_true", help="re-run even if the results already exist")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. --set epochs=3 lr=2e-5")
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

    # ---- data -------------------------------------------------------------------------------
    labels = load_labels(data_dir)
    train_x, train_y = load_split(data_dir, "train", labels, cfg.get("max_train_samples"))
    val_x, val_y = load_split(data_dir, "val", labels)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    collate = TransformerCollator(tokenizer, cfg["max_len"])
    bs, workers = cfg["batch_size"], cfg.get("num_workers", 0)
    train_loader = make_loader(TextDataset(train_x, train_y), collate, bs, True, seed, workers)
    val_loader = make_loader(TextDataset(val_x, val_y), collate, bs, False, seed, workers)
    test_loader, test_x = None, None
    if not args.no_test:
        test_x, test_y = load_split(data_dir, "test", labels)
        test_loader = make_loader(TextDataset(test_x, test_y), collate, bs, False, seed, workers)
    print(f"train {len(train_x)} | val {len(val_x)} | test {len(test_x) if test_x else 'not used'} | classes {labels}")

    # ---- model, optimizer, loss -------------------------------------------------------------
    model = MarbertClassifier(cfg["model_name"], len(labels), cfg.get("pooling", "cls_pooler"), cfg.get("dropout", 0.1)).to(device)
    groups = make_param_groups(model, float(cfg["lr"]), float(cfg.get("weight_decay", 0.0)), float(cfg.get("llrd", 1.0)))
    optimizer = (torch.optim.Adam if cfg.get("optimizer", "adam") == "adam" else torch.optim.AdamW)(groups)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    loss_fn = build_loss(cfg, train_y, len(labels), device)

    # ---- train, select best epoch on validation, test once ----------------------------------
    summary = run_and_report(
        model=model, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
        forward=forward_transformer, optimizer=optimizer, scheduler=scheduler, loss_fn=loss_fn,
        cfg=cfg, device=device, labels=labels, out_dir=out_dir, seed=seed, test_texts=test_x,
        extra={"n_train": len(train_x), "n_val": len(val_x), "n_test": len(test_x) if test_x else None},
    )

    if args.save_model:  # used by app/demo.py
        model_dir = out_dir / "model"
        model_dir.mkdir(exist_ok=True)
        torch.save(model.state_dict(), model_dir / "model.pt")
        model.encoder.config.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        save_json({"labels": labels, "pooling": cfg.get("pooling", "cls_pooler"), "max_len": cfg["max_len"]},
                  model_dir / "meta.json")
        print(f"model saved to {model_dir}")
    print(f"done in {summary['train_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
