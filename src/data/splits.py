"""Stratified train/validation splitting (every class appears in both parts)."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np


def stratified_split(labels: Sequence[int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Split indices into (train, val) keeping the class proportions.

    Classes with at least 2 images always put at least 1 image into validation.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    rng = np.random.RandomState(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels):
        by_class[int(lab)].append(idx)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for lab in sorted(by_class):
        members = np.array(by_class[lab])
        rng.shuffle(members)
        n_val = int(round(len(members) * val_fraction))
        if len(members) >= 2:
            n_val = min(max(n_val, 1), len(members) - 1)
        else:
            n_val = 0
        val_idx.extend(members[:n_val].tolist())
        train_idx.extend(members[n_val:].tolist())
    return sorted(train_idx), sorted(val_idx)


def subsample_stratified(indices: Sequence[int], labels: Sequence[int], fraction: float, seed: int) -> list[int]:
    """Keep ``fraction`` of ``indices`` per class (at least 1 image per class)."""
    if fraction >= 1.0:
        return list(indices)
    rng = np.random.RandomState(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx in indices:
        by_class[int(labels[idx])].append(idx)
    kept: list[int] = []
    for lab in sorted(by_class):
        members = np.array(by_class[lab])
        rng.shuffle(members)
        kept.extend(members[: max(1, int(round(len(members) * fraction)))].tolist())
    return sorted(kept)


def class_counts(labels: Sequence[int], indices: Sequence[int] | None, num_classes: int) -> np.ndarray:
    idx = range(len(labels)) if indices is None else indices
    counts = np.zeros(num_classes, dtype=int)
    for i in idx:
        counts[int(labels[i])] += 1
    return counts
