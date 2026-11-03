"""Plots for the data understanding / EDA task."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.transforms import denormalize
from ..utils.io import ensure_dir


def _save(fig, path: str | Path) -> str:
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_class_distribution(counts: dict[str, np.ndarray], class_names: Sequence[str], path) -> str:
    """Bar plot of images per class for each split + histogram of per-class counts."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    x = np.arange(len(class_names))
    width = 0.8 / max(1, len(counts))
    for i, (name, c) in enumerate(counts.items()):
        axes[0].bar(x + i * width, c, width=width, label=f"{name} (n={int(c.sum())})")
    axes[0].set_xlabel("class index")
    axes[0].set_ylabel("images")
    axes[0].set_title("Images per class")
    axes[0].legend()
    first = next(iter(counts.values()))
    axes[1].hist(first, bins=min(20, max(3, int(first.max() - first.min()) + 1)), color="tab:blue")
    axes[1].set_xlabel("images in a class")
    axes[1].set_ylabel("number of classes")
    axes[1].set_title(f"Class sizes ({list(counts)[0]})")
    return _save(fig, path)


def plot_image_statistics(df: pd.DataFrame, path) -> str:
    ok = df[~df["corrupted"]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].scatter(ok["width"], ok["height"], s=4, alpha=0.4)
    axes[0, 0].set_xlabel("width (px)")
    axes[0, 0].set_ylabel("height (px)")
    axes[0, 0].set_title("Image sizes")
    axes[0, 1].hist(ok["aspect"], bins=40, color="tab:orange")
    axes[0, 1].set_xlabel("width / height")
    axes[0, 1].set_title("Aspect ratio")
    axes[0, 2].hist(ok["brightness"], bins=40, color="tab:green")
    axes[0, 2].set_xlabel("mean brightness (0-1)")
    axes[0, 2].set_title("Brightness")
    axes[1, 0].hist(np.log10(ok["blur"] + 1e-3), bins=40, color="tab:red")
    axes[1, 0].set_xlabel("log10 variance of Laplacian (low = blurry)")
    axes[1, 0].set_title("Sharpness")
    axes[1, 1].hist(ok["saturation"], bins=40, color="tab:purple")
    axes[1, 1].set_xlabel("mean colour saturation proxy")
    axes[1, 1].set_title("Colourfulness (near 0 = grayscale)")
    modes = ok["mode"].value_counts()
    axes[1, 2].bar(modes.index.astype(str), modes.values, color="tab:gray")
    axes[1, 2].set_title("Stored image mode")
    axes[1, 2].set_ylabel("images")
    return _save(fig, path)


def plot_channel_statistics(mean: Sequence[float], std: Sequence[float], path) -> str:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(3)
    ax.bar(x - 0.2, mean, 0.4, label="mean", color=["#d62728", "#2ca02c", "#1f77b4"])
    ax.bar(x + 0.2, std, 0.4, label="std", color=["#d6272888", "#2ca02c88", "#1f77b488"])
    ax.set_xticks(x, ["R", "G", "B"])
    ax.set_title("Dataset pixel statistics (0-1 scale)")
    ax.legend()
    return _save(fig, path)


def plot_sample_grid(images: list, titles: list[str], path, cols: int = 4) -> str:
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, title in zip(axes.ravel(), images, titles):
        ax.imshow(img)
        ax.set_title(textwrap.fill(title, 38), fontsize=7)
    return _save(fig, path)


def plot_caption_statistics(raw: dict, clean: dict, path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    bins = np.arange(0, max(raw["length_max"], 2) + 2, 1)
    axes[0].hist(raw["lengths"], bins=bins, alpha=0.6, label="raw", color="tab:gray")
    axes[0].hist(clean["lengths"], bins=bins, alpha=0.6, label="cleaned", color="tab:blue")
    axes[0].set_xlim(0, min(60, bins[-1]))
    axes[0].set_xlabel("words per caption")
    axes[0].set_ylabel("captions")
    axes[0].set_title("Caption length")
    axes[0].legend()
    words, counts = zip(*clean["top_words"][:20]) if clean["top_words"] else ([], [])
    axes[1].barh(list(words)[::-1], list(counts)[::-1], color="tab:green")
    axes[1].set_title("Top-20 words (cleaned)")
    wc = np.array(sorted(clean["word_counts"].values(), reverse=True))
    if len(wc):
        axes[2].loglog(np.arange(1, len(wc) + 1), wc)
    axes[2].set_xlabel("word rank")
    axes[2].set_ylabel("frequency")
    axes[2].set_title(f"Zipf curve (vocab={clean['vocab_size']})")
    return _save(fig, path)


def plot_augmentation_examples(source, indices: Sequence[int], transform, cfg, path, n_aug: int = 5) -> str:
    """Row per image: the original followed by ``n_aug`` random augmentations."""
    mean, std = cfg["data"]["mean"], cfg["data"]["std"]
    fig, axes = plt.subplots(len(indices), n_aug + 1, figsize=(2.6 * (n_aug + 1), 2.6 * len(indices)))
    axes = np.atleast_2d(axes)
    for r, idx in enumerate(indices):
        img = source.get_image(idx)
        axes[r, 0].imshow(img)
        axes[r, 0].set_title("original", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(denormalize(transform(img), mean, std))
            axes[r, c].set_title(f"augmented {c}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    return _save(fig, path)


def plot_augmentation_presets(source, idx: int, presets: dict, cfg, path, n_aug: int = 4) -> str:
    """Compare augmentation presets on one image (rows = presets)."""
    from ..data.transforms import build_train_transform
    from ..utils.config import deep_merge

    mean, std = cfg["data"]["mean"], cfg["data"]["std"]
    img = source.get_image(idx)
    fig, axes = plt.subplots(len(presets), n_aug + 1, figsize=(2.6 * (n_aug + 1), 2.6 * len(presets)))
    axes = np.atleast_2d(axes)
    for r, preset in enumerate(presets):
        tf = build_train_transform(deep_merge(dict(cfg), {"data": {"augmentation": {"preset": preset}}}))
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"preset: {preset}", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(denormalize(tf(img), mean, std))
    for ax in axes.ravel():
        ax.axis("off")
    return _save(fig, path)
