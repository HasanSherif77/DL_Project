"""Training curves, confusion matrix, model comparison and tuning comparison plots."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.io import ensure_dir


def _save(fig, path) -> str:
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_training_curves(history: pd.DataFrame, path, title: str = "") -> str:
    """Training vs validation loss and accuracy per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_acc"], label="train")
    axes[1].plot(history["epoch"], history["val_acc"], label="validation")
    best = history["val_acc"].idxmax()
    axes[1].scatter([history.loc[best, "epoch"]], [history.loc[best, "val_acc"]], color="red", zorder=3,
                    label=f"best val {history.loc[best, 'val_acc']:.3f}")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path, title: str = "Confusion matrix (row-normalised)") -> str:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("predicted class index")
    ax.set_ylabel("true class index")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def plot_per_class_f1(report: pd.DataFrame, path, n: int = 15) -> str:
    worst = report.sort_values("f1").head(n)
    fig, ax = plt.subplots(figsize=(7, 0.35 * n + 1.5))
    ax.barh(worst["class"][::-1], worst["f1"][::-1], color="tab:red")
    ax.set_xlabel("F1")
    ax.set_title(f"{n} hardest classes")
    return _save(fig, path)


def plot_model_comparison(df: pd.DataFrame, path, best_run: str | None = None) -> str:
    """Bar chart of val and test accuracy per run (scratch vs transfer learning ...)."""
    df = df.sort_values("val_acc")
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(df) + 2))
    y = np.arange(len(df))
    ax.barh(y + 0.2, df["val_acc"], 0.4, label="validation acc", color="tab:blue")
    if "test_acc" in df and df["test_acc"].notna().any():
        ax.barh(y - 0.2, df["test_acc"], 0.4, label="test acc", color="tab:orange")
    labels = [f"{r.run_name}{'  *' if r.run_name == best_run else ''}" for r in df.itertuples()]
    ax.set_yticks(y, labels)
    ax.set_xlabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_title("Model comparison  (* = selected on validation accuracy)")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_tuning_comparison(results: dict[str, pd.DataFrame], path) -> str:
    """Grid vs random: best-so-far curves (by trial and by time) and score distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, df in results.items():
        ok = df[df["score"].notna()].reset_index(drop=True)
        best = ok["score"].cummax()
        axes[0].plot(np.arange(1, len(ok) + 1), best, marker="o", label=name)
        axes[1].plot(ok["elapsed_s"] / 60.0, best, marker="o", label=name)
    axes[0].set_xlabel("trial")
    axes[0].set_ylabel("best validation accuracy so far")
    axes[0].set_title("Best score vs number of trials")
    axes[1].set_xlabel("minutes")
    axes[1].set_title("Best score vs wall-clock time")
    for ax in axes[:2]:
        ax.legend()
        ax.grid(alpha=0.3)
    data = [df["score"].dropna().values for df in results.values()]
    axes[2].boxplot(data, tick_labels=list(results), showmeans=True)
    for i, d in enumerate(data, start=1):
        axes[2].scatter(np.full(len(d), i) + np.random.RandomState(0).uniform(-0.08, 0.08, len(d)), d,
                        alpha=0.6, s=18)
    axes[2].set_ylabel("validation accuracy")
    axes[2].set_title("Score distribution over all trials")
    return _save(fig, path)


def plot_benchmark(rows: Sequence[dict], path) -> str:
    """Horizontal bar chart: ours vs references (rows have name, accuracy (0-100), kind)."""
    rows = sorted(rows, key=lambda r: r["accuracy"])
    colors = {"ours": "tab:blue", "open-source (run by us)": "tab:green", "published": "tab:gray"}
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.8))
    ax.barh([r["name"] for r in rows], [r["accuracy"] for r in rows],
            color=[colors.get(r["kind"], "tab:purple") for r in rows])
    for i, r in enumerate(rows):
        ax.text(r["accuracy"] + 0.3, i, f"{r['accuracy']:.1f}", va="center", fontsize=8)
    ax.set_xlabel("top-1 accuracy (%) on the CUB-200-2011 test split")
    ax.set_xlim(0, 105)
    ax.set_title("Benchmark")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), loc="lower right", fontsize=8)
    return _save(fig, path)
