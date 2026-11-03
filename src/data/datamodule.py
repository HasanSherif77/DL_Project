"""Datasets and DataLoaders for classification."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader, Dataset

from ..utils.seed import seed_worker
from .sources import RecordSource, build_sources
from .splits import stratified_split, subsample_stratified
from .transforms import build_eval_transform, build_train_transform


class ImageDataset(Dataset):
    """A view on ``source`` restricted to ``indices`` with a transform applied."""

    def __init__(self, source: RecordSource, indices, transform):
        self.source = source
        self.indices = list(indices)
        self.transform = transform
        self._labels = source.labels

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        return self.transform(self.source.get_image(idx)), int(self._labels[idx])

    def raw_image(self, i: int):
        """The untransformed RGB image (for plots)."""
        return self.source.get_image(self.indices[i])


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader | None
    class_names: list[str]
    splits: dict = field(default_factory=dict)
    train_source: RecordSource | None = None
    test_source: RecordSource | None = None


def _loader(ds, batch_size, shuffle, cfg, drop_last=False) -> DataLoader:
    workers = int(cfg["data"].get("num_workers", 2))
    gen = torch.Generator()
    gen.manual_seed(int(cfg.get("seed", 0)))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=drop_last and len(ds) >= batch_size,
        worker_init_fn=seed_worker if workers > 0 else None,
        generator=gen,
    )


def build_dataloaders(cfg, sources: tuple[RecordSource, RecordSource] | None = None,
                      include_test: bool = True) -> DataBundle:
    """Build train/val/test loaders. Val is a stratified part of the TRAIN split."""
    train_src, test_src = sources if sources is not None else build_sources(cfg)
    dcfg = cfg["data"]
    seed = int(cfg.get("seed", 0))

    train_idx, val_idx = stratified_split(train_src.labels, float(dcfg.get("val_fraction", 0.15)), seed)
    frac = float(dcfg.get("train_fraction", 1.0))
    train_idx_used = subsample_stratified(train_idx, train_src.labels, frac, seed)

    train_ds = ImageDataset(train_src, train_idx_used, build_train_transform(cfg))
    val_ds = ImageDataset(train_src, val_idx, build_eval_transform(cfg))
    bs, ebs = int(dcfg.get("batch_size", 64)), int(dcfg.get("eval_batch_size", 128))

    test_loader = None
    if include_test:
        test_ds = ImageDataset(test_src, range(len(test_src)), build_eval_transform(cfg))
        test_loader = _loader(test_ds, ebs, False, cfg)

    return DataBundle(
        train_loader=_loader(train_ds, bs, True, cfg, drop_last=True),
        val_loader=_loader(val_ds, ebs, False, cfg),
        test_loader=test_loader,
        class_names=list(train_src.class_names),
        splits={"train": train_idx_used, "train_full": train_idx, "val": val_idx},
        train_source=train_src,
        test_source=test_src,
    )
