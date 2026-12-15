"""Generic epoch-based training loop shared by the Milestone 2 tasks (Template Method pattern).

``EpochTrainer.fit`` owns everything that is the same for every task: optimiser with separate
encoder / decoder learning rates, warm-up + cosine schedule, mixed precision, gradient clipping,
the encoder freeze schedule, per-epoch logging to the tracker, early stopping and "keep the best
checkpoint". A task only says how to compute the loss of one batch (``training_loss``) and how
to score the validation set (``validate``). The classification Trainer of Milestone 1 is left
unchanged so its results stay reproducible.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from ..utils.io import ensure_dir
from ..utils.tracking import NullTracker, Tracker
from .trainer import build_scheduler

log = logging.getLogger(__name__)


def build_task_optimizer(model: nn.Module, tcfg) -> torch.optim.Optimizer:
    """Encoder parameters get ``lr * encoder_lr_mult``; everything else gets ``lr``.

    All encoder parameters are added even when the encoder starts frozen, so unfreezing later
    (``freeze_encoder_epochs: N``) needs no new optimiser. Frozen parameters have no gradient and
    are simply skipped by the optimiser. Norm/bias parameters get no weight decay.
    """
    lr, wd = float(tcfg["lr"]), float(tcfg.get("weight_decay", 0.0))
    enc_mult = float(tcfg.get("encoder_lr_mult", 1.0))
    enc_ids = {id(p) for p in model.encoder.parameters()}
    buckets: dict[tuple[str, bool], list] = {}
    for p in model.parameters():
        part = "encoder" if id(p) in enc_ids else "decoder"
        if part == "decoder" and not p.requires_grad:
            continue
        buckets.setdefault((part, p.ndim <= 1), []).append(p)
    groups = [{"params": ps, "lr": lr * (enc_mult if part == "encoder" else 1.0),
               "weight_decay": 0.0 if no_decay else wd, "name": f"{part}_{'nodecay' if no_decay else 'decay'}"}
              for (part, no_decay), ps in buckets.items()]
    name = str(tcfg.get("optimizer", "adamw")).lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer '{name}' (use adamw | adam | sgd)")


@dataclass
class FitResult:
    best_score: float
    best_epoch: int
    history: pd.DataFrame
    best_ckpt: Path | None
    train_time_s: float
    epochs_run: int = 0
    extra: dict = field(default_factory=dict)


class EpochTrainer(ABC):
    #: name of the validation metric used to keep the best checkpoint, and its direction
    monitor: str = "val_loss"
    mode: str = "min"

    def __init__(self, model: nn.Module, cfg, device: torch.device, run_dir: str | Path | None = None,
                 tracker: Tracker | None = None):
        self.model = model.to(device)
        self.cfg = cfg
        self.tcfg = cfg["train"]
        self.device = device
        self.run_dir = ensure_dir(run_dir) if run_dir else None
        self.tracker = tracker or NullTracker()
        self.use_amp = bool(self.tcfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

    # ---- what a task must define ------------------------------------------------------------
    @abstractmethod
    def training_loss(self, batch) -> tuple[torch.Tensor, int]:
        """Loss of one training batch and the number of samples in it."""

    @abstractmethod
    def validate(self, loader) -> dict[str, float]:
        """Validation metrics. Must contain ``self.monitor`` (keys WITHOUT the 'val_' prefix)."""

    def checkpoint_extras(self) -> dict:
        """Extra objects stored in the checkpoint (e.g. the caption vocabulary)."""
        return {}

    # ---- shared machinery ---------------------------------------------------------------------
    def _apply_freeze_schedule(self, epoch: int) -> None:
        n = int(self.tcfg.get("freeze_encoder_epochs", 0))
        frozen = n == -1 or (n > 0 and epoch <= n)
        self.model.set_encoder_trainable(not frozen)

    def _better(self, score: float, best: float | None) -> bool:
        if best is None:
            return True
        return score < best if self.mode == "min" else score > best

    def _train_epoch(self, loader, optimizer, scheduler) -> float:
        self.model.train()
        clip = float(self.tcfg.get("grad_clip", 0) or 0)
        loss_sum, n = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                loss, bs = self.training_loss(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN/inf - the learning rate is probably too high")
            self.scaler.scale(loss).backward()
            if clip > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * bs
            n += bs
        return loss_sum / max(1, n)

    def save_checkpoint(self, path: Path, epoch: int, score: float) -> None:
        payload = {
            "model_state": self.model.state_dict(),
            "config": self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg),
            "epoch": epoch,
            "monitor": self.monitor,
            "score": score,
        }
        payload.update(self.checkpoint_extras())
        torch.save(payload, path)

    def fit(self, train_loader, val_loader) -> FitResult:
        epochs = int(self.tcfg["epochs"])
        optimizer = build_task_optimizer(self.model, self.tcfg)
        scheduler = build_scheduler(optimizer, self.tcfg, len(train_loader))
        patience = int(self.tcfg.get("early_stopping_patience", 0))
        ckpt_path = self.run_dir / "best.pt" if self.run_dir else None
        best, best_epoch, bad, history = None, 0, 0, []
        start = time.time()

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self._apply_freeze_schedule(epoch)
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            val = self.validate(val_loader)
            row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()},
                   "lr": optimizer.param_groups[-1]["lr"], "epoch_time_s": time.time() - t0}
            history.append(row)
            self.tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            score = float(val[self.monitor])
            log.info("epoch %3d/%d  train_loss %.4f  %s", epoch, epochs, train_loss,
                     "  ".join(f"val_{k} {v:.4f}" for k, v in val.items()))
            if self._better(score, best):
                best, best_epoch, bad = score, epoch, 0
                if ckpt_path is not None:
                    self.save_checkpoint(ckpt_path, epoch, score)
            else:
                bad += 1
                if patience and bad >= patience:
                    log.info("early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                    break

        hist = pd.DataFrame(history)
        if self.run_dir:
            hist.to_csv(self.run_dir / "history.csv", index=False)
        return FitResult(float(best), best_epoch, hist, ckpt_path, time.time() - start, epochs_run=len(hist))
