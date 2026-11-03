"""Benchmarking against open-source models / published results (Section 5.11).

Two kinds of reference:
  1. an open-source model RUN BY US with our data, split and metrics: a frozen ImageNet-pretrained
     backbone + a linear classifier ("linear probe"). Perfectly fair: same split, same metrics.
  2. published numbers that YOU look up and write into configs/benchmarks.yaml.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.datamodule import build_dataloaders
from ..models.registry import build_encoder
from ..training.pipeline import collect_runs
from ..utils.config import load_config
from ..utils.io import ensure_dir, save_json
from ..utils.seed import get_device, set_seed
from ..visualization.results_plots import plot_benchmark
from .metrics import classification_metrics

log = logging.getLogger(__name__)


@torch.no_grad()
def extract_features(encoder: nn.Module, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def run_linear_probe(cfg, backbone: str = "resnet50", epochs: int = 100, sources=None) -> dict:
    """Frozen pretrained ``backbone`` + linear classifier. Hyperparameters chosen on validation."""
    set_seed(int(cfg.get("seed", 0)))
    device = get_device(cfg.get("device", "auto"))
    bundle = build_dataloaders(cfg, sources, include_test=True)
    mcfg = {"name": backbone, "pretrained": True}
    encoder = build_encoder(mcfg).to(device)

    # features from the deterministic eval transform (no augmentation)
    train_eval_loader = torch.utils.data.DataLoader(
        type(bundle.val_loader.dataset)(bundle.train_source, bundle.splits["train"],
                                        bundle.val_loader.dataset.transform),
        batch_size=int(cfg["data"].get("eval_batch_size", 128)), shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 2)))
    xtr, ytr = extract_features(encoder, train_eval_loader, device)
    xva, yva = extract_features(encoder, bundle.val_loader, device)
    xte, yte = extract_features(encoder, bundle.test_loader, device)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva, xte = [(v - mu) / sd for v in (xtr, xva, xte)]

    n_cls = len(bundle.class_names)
    best = {"val_acc": -1.0}
    for wd in (1e-4, 1e-3, 1e-2):
        clf = nn.Linear(xtr.shape[1], n_cls).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr), 256):
                idx = perm[i:i + 256]
                loss = nn.functional.cross_entropy(clf(xtr[idx].to(device)), ytr[idx].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        with torch.no_grad():
            val_acc = float((clf(xva.to(device)).argmax(1).cpu() == yva).float().mean())
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "weight_decay": wd, "clf": clf}
    with torch.no_grad():
        logits = best["clf"](xte.to(device)).cpu()
    metrics = classification_metrics(yte, logits.argmax(1), logits, n_cls)
    return {"backbone": backbone, "val_accuracy": best["val_acc"], "weight_decay": best["weight_decay"],
            "test": metrics}


def run_benchmark(cfg, bench_cfg_path: str | Path, backbone: str = "resnet50", skip_probe: bool = False,
                  sources=None) -> pd.DataFrame:
    out = ensure_dir(Path(cfg["paths"]["outputs"]) / "benchmark")
    rows = []

    runs = collect_runs(Path(cfg["paths"]["outputs"]) / "runs")
    if not runs.empty and "test_acc" in runs:
        for r in runs.dropna(subset=["test_acc"]).itertuples():
            rows.append({"name": f"ours: {r.run_name}", "accuracy": 100 * r.test_acc, "kind": "ours",
                         "notes": f"{r.model}, pretrained={r.pretrained}"})

    if not skip_probe:
        probe = run_linear_probe(cfg, backbone, sources=sources)
        save_json(probe, out / f"linear_probe_{backbone}.json")
        rows.append({"name": f"open-source: frozen {backbone} + linear (run by us)",
                     "accuracy": 100 * probe["test"]["accuracy"], "kind": "open-source (run by us)",
                     "notes": "same split and metrics; ImageNet weights from torchvision"})

    bench = load_config(bench_cfg_path) if Path(bench_cfg_path).exists() else {}
    for ref in bench.get("references", []) or []:
        if ref.get("top1_accuracy") is not None:
            rows.append({"name": f"published: {ref['name']}", "accuracy": float(ref["top1_accuracy"]),
                         "kind": "published", "notes": f"{ref.get('source', '')} | {ref.get('notes', '')}"})

    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError("Nothing to benchmark yet: train a model first (and/or fill configs/benchmarks.yaml)")
    df.to_csv(out / "benchmark.csv", index=False)
    plot_benchmark(rows, out / "benchmark.png")
    return df
