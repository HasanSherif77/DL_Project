"""Figures for Milestone 2: training curves with any metric, colourisation grids, caption examples."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .results_plots import _save


def plot_task_curves(history: pd.DataFrame, path, metrics: Sequence[str], title: str = "") -> str:
    """Train vs validation loss, plus one panel per validation metric."""
    metrics = [m for m in metrics if f"val_{m}" in history]
    fig, axes = plt.subplots(1, 1 + len(metrics), figsize=(5 * (1 + len(metrics)), 3.8))
    axes = np.atleast_1d(axes)
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    if "val_loss" in history:
        axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    for ax, m in zip(axes[1:], metrics):
        ax.plot(history["epoch"], history[f"val_{m}"], color="tab:orange", label=f"validation {m}")
        ax.set_title(m)
        ax.set_xlabel("epoch")
        ax.legend()
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_colorization_grid(gray: np.ndarray, pred: np.ndarray, true: np.ndarray, path,
                           captions: Sequence[str] | None = None, title: str = "") -> str:
    """Rows of [grayscale input | colourised | ground truth]. Arrays: [N,H,W,3] in [0,1]."""
    n = len(gray)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i in range(n):
        for j, (img, name) in enumerate(((gray[i], "grayscale input"), (pred[i], "colourised"),
                                         (true[i], "ground truth"))):
            axes[i, j].imshow(np.clip(img, 0, 1))
            axes[i, j].axis("off")
            label = name if i == 0 else ""
            if j == 1 and captions is not None:
                label = f"{label}\n{captions[i]}" if label else captions[i]
            axes[i, j].set_title(label, fontsize=9)
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_caption_examples(images: np.ndarray, generated: Sequence[str], references: Sequence[Sequence[str]],
                          path, title: str = "", n_refs: int = 2) -> str:
    """Image with its generated caption (bold) above and a few reference captions below.

    The references get their own row of axes, high enough for the longest text of the figure, so they
    can never run into the title of the next image.
    """
    n = len(images)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    titles = [textwrap.fill("GEN: " + g, 42) for g in generated]
    refs = ["\n".join(textwrap.fill("ref: " + r, 50) for r in list(rs)[:n_refs]) for rs in references]
    text_h = 0.15 * max(t.count("\n") + 1 for t in refs) + 0.1        # inches needed below the images
    title_h = 0.17 * max(t.count("\n") + 1 for t in titles) + 0.1
    fig, axes = plt.subplots(2 * rows, cols, figsize=(4.2 * cols, (4.2 + text_h + title_h) * rows), squeeze=False,
                             gridspec_kw={"height_ratios": [4.2, text_h] * rows})
    for ax in axes.flat:
        ax.axis("off")
    for k in range(n):
        r, c = divmod(k, cols)
        axes[2 * r, c].imshow(np.clip(images[k], 0, 1))
        axes[2 * r, c].set_title(titles[k], fontsize=8.5, fontweight="bold", loc="left")
        axes[2 * r + 1, c].text(0, 1, refs[k], transform=axes[2 * r + 1, c].transAxes, fontsize=7.5, va="top", ha="left")
    if title:
        fig.suptitle(title, y=1.0, va="bottom")
    return _save(fig, path)


def plot_bar_comparison(df: pd.DataFrame, metric: str, path, title: str = "", label_col: str = "name") -> str:
    """Horizontal bars of ``metric`` per row of ``df`` (benchmarks / model comparison)."""
    d = df.dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.5))
    ax.barh(d[label_col].astype(str), d[metric], color="tab:blue")
    for y, v in enumerate(d[metric]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel(metric)
    ax.invert_yaxis()
    if title:
        ax.set_title(title)
    return _save(fig, path)


def ensure_parent(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
