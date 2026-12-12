"""Training / evaluation engine used by both the Transformer and the BiLSTM runs.

Protocol (guidelines, Sec. 7):
  * train on the TRAIN split,
  * after every epoch evaluate on the VALIDATION split and remember the best epoch
    (the paper does the same: "identifying the best epoch on development data"),
  * all tuning decisions use validation results only,
  * the TEST split is evaluated exactly once, at the very end, with the best-epoch weights.
"""
import math
import time

import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .evaluation import compute_metrics, plot_curves, save_eval_artifacts
from .utils import save_json


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def build_loss(cfg, train_label_ids, num_labels, device):
    """Cross-entropy, optionally with class weights and/or label smoothing (bonus variants)."""
    weight = None
    if cfg.get("class_weights") == "balanced":
        from .data import class_weights

        weight = torch.tensor(class_weights(train_label_ids, num_labels), dtype=torch.float, device=device)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=float(cfg.get("label_smoothing", 0.0)))


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """'none' = constant learning rate (the paper). 'linear' = linear warm-up, then linear decay to 0."""
    if cfg.get("scheduler", "none") == "none":
        return None
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    opt_steps_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    total = opt_steps_per_epoch * cfg["epochs"]
    warmup = int(float(cfg.get("warmup_ratio", 0.0)) * total)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def predict_loader(model, loader, forward, device, use_amp):
    """Run the model over a loader. Returns (mean loss, gold ids, predicted ids, class probabilities)."""
    model.eval()
    ce_sum = nn.CrossEntropyLoss(reduction="sum")
    total_loss, n = 0.0, 0
    golds, preds, probs = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = forward(model, batch)
        logits = logits.float()
        total_loss += ce_sum(logits, batch["labels"]).item()
        n += len(batch["labels"])
        p = torch.softmax(logits, dim=-1)
        golds.append(batch["labels"].cpu())
        preds.append(p.argmax(dim=-1).cpu())
        probs.append(p.cpu())
    return total_loss / n, torch.cat(golds).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def fit(model, train_loader, val_loader, forward, optimizer, scheduler, loss_fn, cfg, device, labels):
    """Train for cfg['epochs'] epochs. Returns (history, best, seconds); the model ends with the best weights."""
    use_amp = bool(cfg.get("fp16", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # fp16 loss scaling (no-op when disabled)
    monitor_ce = nn.CrossEntropyLoss()                       # plain CE, so curves are comparable across variants
    select_metric = cfg.get("select_metric", "f1_pn")
    patience = cfg.get("patience")
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    pos, neg = cfg.get("pos_label", "positive"), cfg.get("neg_label", "negative")

    history, bad_epochs = [], 0
    best = {"score": -1.0, "epoch": 0, "state": None, "metrics": None}
    start = time.time()

    def _optimizer_step():
        if cfg.get("grad_clip"):
            scaler.unscale_(optimizer)  # clip real (un-scaled) gradients
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        # Only step the LR scheduler when the optimizer step was not skipped due to fp16 overflow.
        if scheduler is not None and (not use_amp or scaler.get_scale() >= old_scale):
            scheduler.step()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}/{cfg['epochs']}", leave=False), start=1):
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = forward(model, batch)
            logits = logits.float()
            # Scale by the actual number of micro-batches in the current accumulation window.
            rem = n_batches % grad_accum
            in_tail = rem != 0 and step_idx > n_batches - rem
            window = rem if in_tail else grad_accum
            loss = loss_fn(logits, batch["labels"]) / window
            scaler.scale(loss).backward()
            if step_idx % grad_accum == 0 or step_idx == n_batches:
                _optimizer_step()
            with torch.no_grad():
                bs = len(batch["labels"])
                loss_sum += monitor_ce(logits, batch["labels"]) * bs
                correct += (logits.argmax(dim=-1) == batch["labels"]).sum()
                seen += bs

        val_loss, y_true, y_pred, _ = predict_loader(model, val_loader, forward, device, use_amp)
        m = compute_metrics(y_true, y_pred, labels, pos, neg)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / seen,
            "train_acc": correct.item() / seen,
            "val_loss": val_loss,
            "val_acc": m["accuracy"],
            "val_f1_macro": m["f1_macro"],
            "val_f1_pn": m["f1_pn"],
            "lr": max(g["lr"] for g in optimizer.param_groups),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"epoch {epoch:>2}/{cfg['epochs']}  train_loss {row['train_loss']:.4f}  val_loss {row['val_loss']:.4f}  "
              f"val_acc {row['val_acc']:.4f}  val_f1_pn {row['val_f1_pn']:.4f}  ({row['seconds']}s)", flush=True)

        if m[select_metric] > best["score"]:
            best.update(score=m[select_metric], epoch=epoch, metrics=m,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                print(f"early stopping: no improvement in {patience} epochs")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])  # go back to the best epoch
    return history, best, time.time() - start


def run_and_report(*, model, train_loader, val_loader, test_loader, forward, optimizer, scheduler, loss_fn,
                   cfg, device, labels, out_dir, seed, test_texts=None, extra=None):
    """fit() -> save curves -> (optionally) evaluate on TEST once -> write run_summary.json.

    run_summary.json is written last, so its existence means the run finished.
    Pass test_loader=None to skip the test set completely (screening runs).
    """
    use_amp = bool(cfg.get("fp16", False)) and device.type == "cuda"
    history, best, seconds = fit(model, train_loader, val_loader, forward, optimizer, scheduler, loss_fn, cfg, device, labels)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    plot_curves(history, out_dir / "curves.png", title=f"{cfg['name']} (seed {seed}) - best epoch {best['epoch']}")

    summary = {
        "name": cfg["name"],
        "seed": seed,
        "select_metric": cfg.get("select_metric", "f1_pn"),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "best_val": best["metrics"],
        "train_seconds": round(seconds, 1),
        "test": None,
        "config": cfg,
    }
    if extra:
        summary.update(extra)

    if test_loader is not None:  # <-- the one and only look at the test split
        test_loss, y_true, y_pred, probs = predict_loader(model, test_loader, forward, device, use_amp)
        test_metrics = compute_metrics(y_true, y_pred, labels, cfg.get("pos_label", "positive"), cfg.get("neg_label", "negative"))
        test_metrics["loss"] = test_loss
        save_eval_artifacts(out_dir, "test", y_true, y_pred, probs, labels, test_metrics, texts=test_texts)
        summary["test"] = test_metrics
        print(f"TEST  accuracy {test_metrics['accuracy']:.4f}  macro-F1 {test_metrics['f1_macro']:.4f}  "
              f"F1-PN {test_metrics['f1_pn']:.4f}")

    save_json(summary, out_dir / "run_summary.json")
    return summary
