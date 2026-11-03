"""Run a model over a DataLoader and collect logits / predictions."""
from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def collect_predictions(model: nn.Module, loader, device, criterion: nn.Module | None = None,
                        amp: bool = False) -> dict:
    """Returns dict(logits [N,C] cpu tensor, preds, targets (cpu long tensors), loss (float|None))."""
    model.eval()
    logits_all, targets_all = [], []
    loss_sum, n = 0.0, 0
    use_amp = amp and device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            if criterion is not None:
                loss_sum += float(criterion(logits.float(), y)) * y.size(0)
        n += y.size(0)
        logits_all.append(logits.float().cpu())
        targets_all.append(y.cpu())
    logits = torch.cat(logits_all)
    return {
        "logits": logits,
        "preds": logits.argmax(1),
        "targets": torch.cat(targets_all),
        "loss": (loss_sum / max(1, n)) if criterion is not None else None,
    }
