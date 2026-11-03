"""Generic training loop for classification.

Works with ANY encoder from the registry: the trainer only needs a model that maps images to logits
and exposes ``set_encoder_trainable`` (for the frozen / two-phase transfer-learning schedule).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from ..evaluation.predict import collect_predictions
from ..utils.io import ensure_dir
from ..utils.tracking import NullTracker, Tracker

log = logging.getLogger(__name__)


# -------------------------------------------------------------------------------------
# optimiser / scheduler factories
# -------------------------------------------------------------------------------------
def build_optimizer(model, tcfg) -> torch.optim.Optimizer:
    """Separate parameter groups: encoder vs head learning rate, and no weight decay on norm/bias."""
    lr, wd = float(tcfg["lr"]), float(tcfg["weight_decay"])
    enc_mult = float(tcfg.get("encoder_lr_mult", 1.0))
    skip_norm = bool(tcfg.get("no_decay_norm_bias", True))
    groups = []
    for part, module, part_lr in (("encoder", model.encoder, lr * enc_mult), ("head", model.head, lr)):
        decay, no_decay = [], []
        for p in module.parameters():
            (no_decay if (skip_norm and p.ndim <= 1) else decay).append(p)
        if decay:
            groups.append({"params": decay, "lr": part_lr, "weight_decay": wd, "name": f"{part}_decay"})
        if no_decay:
            groups.append({"params": no_decay, "lr": part_lr, "weight_decay": 0.0, "name": f"{part}_nodecay"})
    name = str(tcfg.get("optimizer", "adamw")).lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer '{name}' (use adamw | sgd)")


def build_scheduler(optimizer, tcfg, steps_per_epoch: int):
    """Per-step schedule: linear warm-up, then cosine / step / constant."""
    total = max(1, int(tcfg["epochs"]) * steps_per_epoch)
    warm = int(float(tcfg.get("warmup_epochs", 0)) * steps_per_epoch)
    floor = float(tcfg.get("min_lr_ratio", 0.0))
    kind = str(tcfg.get("scheduler", "cosine")).lower()

    def factor(step: int) -> float:
        if warm > 0 and step < warm:
            return (step + 1) / warm
        if kind == "none":
            return 1.0
        progress = min(1.0, (step - warm) / max(1, total - warm))
        if kind == "cosine":
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
        if kind == "step":
            return 1.0 if progress < 0.5 else (0.1 if progress < 0.75 else 0.01)
        raise ValueError(f"Unknown scheduler '{kind}' (use cosine | step | none)")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# -------------------------------------------------------------------------------------
@dataclass
class TrainResult:
    best_val_acc: float
    best_epoch: int
    history: pd.DataFrame
    best_ckpt: Path | None
    train_time_s: float
    epochs_run: int = 0
    extra: dict = field(default_factory=dict)


class Trainer:
    def __init__(self, model: nn.Module, cfg, device: torch.device, class_names: list[str],
                 run_dir: str | Path | None = None, tracker: Tracker | None = None):
        self.model = model.to(device)
        self.cfg = cfg
        self.tcfg = cfg["train"]
        self.device = device
        self.class_names = class_names
        self.run_dir = ensure_dir(run_dir) if run_dir else None
        self.tracker = tracker or NullTracker()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(self.tcfg.get("label_smoothing", 0.0)))
        self.use_amp = bool(self.tcfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

    # -- freeze schedule ------------------------------------------------------------------
    def _apply_freeze_schedule(self, epoch: int) -> None:
        n = int(self.tcfg.get("freeze_encoder_epochs", 0))
        frozen = n == -1 or (n > 0 and epoch <= n)
        self.model.set_encoder_trainable(not frozen)

    # -- one epoch --------------------------------------------------------------------------
    def _train_epoch(self, loader, optimizer, scheduler) -> tuple[float, float]:
        self.model.train()
        loss_sum, correct, n = 0.0, 0, 0
        clip = float(self.tcfg.get("grad_clip", 0) or 0)
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN/inf - the learning rate is probably too high")
            self.scaler.scale(loss).backward()
            if clip > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * y.size(0)
            correct += int((logits.argmax(1) == y).sum())
            n += y.size(0)
        return loss_sum / max(1, n), correct / max(1, n)

    def evaluate(self, loader) -> dict:
        out = collect_predictions(self.model, loader, self.device, self.criterion, self.use_amp)
        out["acc"] = float((out["preds"] == out["targets"]).float().mean())
        return out

    # -- full run -----------------------------------------------------------------------------
    def save_checkpoint(self, path: Path, epoch: int, val_acc: float) -> None:
        torch.save({
            "model_state": self.model.state_dict(),
            "config": self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg),
            "class_names": self.class_names,
            "epoch": epoch,
            "val_acc": val_acc,
        }, path)

    def fit(self, train_loader, val_loader) -> TrainResult:
        epochs = int(self.tcfg["epochs"])
        optimizer = build_optimizer(self.model, self.tcfg)
        scheduler = build_scheduler(optimizer, self.tcfg, len(train_loader))
        patience = int(self.tcfg.get("early_stopping_patience", 0))
        best_acc, best_epoch, bad = -1.0, 0, 0
        ckpt_path = self.run_dir / "best.pt" if self.run_dir else None
        history = []
        start = time.time()

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self._apply_freeze_schedule(epoch)
            tr_loss, tr_acc = self._train_epoch(train_loader, optimizer, scheduler)
            val = self.evaluate(val_loader)
            row = {
                "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": val["loss"], "val_acc": val["acc"],
                "lr": optimizer.param_groups[-1]["lr"], "epoch_time_s": time.time() - t0,
            }
            history.append(row)
            self.tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            log.info("epoch %3d/%d  train %.4f/%.3f  val %.4f/%.3f  (%.0fs)", epoch, epochs,
                     tr_loss, tr_acc, val["loss"], val["acc"], row["epoch_time_s"])

            if val["acc"] > best_acc:
                best_acc, best_epoch, bad = val["acc"], epoch, 0
                if ckpt_path is not None:
                    self.save_checkpoint(ckpt_path, epoch, best_acc)
            else:
                bad += 1
                if patience and bad >= patience:
                    log.info("early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                    break

        hist = pd.DataFrame(history)
        if self.run_dir:
            hist.to_csv(self.run_dir / "history.csv", index=False)
        return TrainResult(best_acc, best_epoch, hist, ckpt_path, time.time() - start, epochs_run=len(hist))
