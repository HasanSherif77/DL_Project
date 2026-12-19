"""Datasets and loaders for Milestone 2 (colourisation and captioning).

Both tasks use the SAME split as classification: validation = the stratified part of the TRAIN
split (``data.val_fraction``, same seed), test = the official CUB test split. So no image the
encoder was selected on in Milestone 1 leaks into a Milestone 2 test score.

Augmentation is deliberately different from classification:
  * colourisation: geometry only (crop + horizontal flip). Colour jitter would change the TARGET
    colours, i.e. teach the model wrong colours.
  * captioning: geometry only, and no rotation. The captions describe colours ("red crown"), so the
    image colours must stay true to the text.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .datamodule import _loader
from .sources import RecordSource, build_sources
from .splits import stratified_split, subsample_stratified


# ------------------------------------------------------------------------------------------------
# transforms (output: RGB tensor in [0,1], NOT normalised - each model normalises itself)
# ------------------------------------------------------------------------------------------------
def _sizes(cfg) -> tuple[int, int]:
    d = cfg["data"]
    size = int(d.get("image_size", 224))
    return size, int(d.get("resize_size") or round(size / 0.875))


def geometric_train_transform(cfg) -> T.Compose:
    size, _ = _sizes(cfg)
    scale = tuple((cfg.get("task_augmentation", {}) or {}).get("crop_scale", (0.6, 1.0)))
    return T.Compose([T.RandomResizedCrop(size, scale=scale, ratio=(0.8, 1.25)),
                      T.RandomHorizontalFlip(), T.ToTensor()])


def plain_eval_transform(cfg) -> T.Compose:
    size, resize = _sizes(cfg)
    return T.Compose([T.Resize(resize), T.CenterCrop(size), T.ToTensor()])


def normalize_batch(x: torch.Tensor, cfg) -> torch.Tensor:
    """[0,1] RGB batch -> normalised with the dataset/ImageNet statistics used by the encoder."""
    mean = torch.tensor(cfg["data"]["mean"], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["data"]["std"], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ------------------------------------------------------------------------------------------------
# colourisation
# ------------------------------------------------------------------------------------------------
class ColorizationDataset(Dataset):
    """Returns the colour image in [0,1]. The (grayscale input, colour target) pair is built from it
    on the GPU (L channel = input, ab channels = target), exactly as Section 3 of the brief says."""

    def __init__(self, source: RecordSource, indices, transform):
        self.source, self.indices, self.transform = source, list(indices), transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.transform(self.source.get_image(self.indices[i])), self.indices[i]


# ------------------------------------------------------------------------------------------------
# captioning
# ------------------------------------------------------------------------------------------------
class CaptionTrainDataset(Dataset):
    """One item per IMAGE; each time an image is drawn, one of its (up to 10) captions is picked
    at random. Over the epochs the model sees all captions, and every epoch has the same size."""

    def __init__(self, source, indices, captions: list[list[str]], vocab, transform, max_len: int):
        keep = [i for i in indices if captions[i]]
        self.source, self.indices, self.captions = source, keep, captions
        self.vocab, self.transform, self.max_len = vocab, transform, max_len

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        caption = random.choice(self.captions[idx])
        tokens = torch.tensor(self.vocab.encode(caption, self.max_len), dtype=torch.long)
        return self.transform(self.source.get_image(idx)), tokens


class CaptionEvalDataset(Dataset):
    """Image + its index (the references are looked up by index when scoring)."""

    def __init__(self, source, indices, captions: list[list[str]], transform):
        self.source = source
        self.indices = [i for i in indices if captions[i]]
        self.captions, self.transform = captions, transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        return self.transform(self.source.get_image(idx)), idx

    def references(self, positions) -> list[list[str]]:
        return [self.captions[self.indices[p]] for p in positions]


def make_caption_collate(pad_idx: int):
    def collate(batch):
        images = torch.stack([b[0] for b in batch])
        tokens = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=pad_idx)
        return images, tokens
    return collate


# ------------------------------------------------------------------------------------------------
@dataclass
class TaskSplits:
    train_src: RecordSource
    test_src: RecordSource
    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]
    extra: dict = field(default_factory=dict)


def build_task_splits(cfg, sources=None) -> TaskSplits:
    train_src, test_src = sources if sources is not None else build_sources(cfg)
    d, seed = cfg["data"], int(cfg.get("seed", 0))
    train_idx, val_idx = stratified_split(train_src.labels, float(d.get("val_fraction", 0.15)), seed)
    train_idx = subsample_stratified(train_idx, train_src.labels, float(d.get("train_fraction", 1.0)), seed)
    test_idx = list(range(len(test_src)))
    max_test = d.get("max_test_images")
    if max_test:                       # quick evaluation on a fixed, class-balanced subset
        test_idx = subsample_stratified(test_idx, test_src.labels, min(1.0, int(max_test) / len(test_src)), seed)
    return TaskSplits(train_src, test_src, train_idx, val_idx, test_idx)


def colorization_loaders(cfg, splits: TaskSplits) -> tuple[DataLoader, DataLoader, DataLoader]:
    d = cfg["data"]
    bs, ebs = int(d.get("batch_size", 32)), int(d.get("eval_batch_size", 64))
    tr = ColorizationDataset(splits.train_src, splits.train_idx, geometric_train_transform(cfg))
    va = ColorizationDataset(splits.train_src, splits.val_idx, plain_eval_transform(cfg))
    te = ColorizationDataset(splits.test_src, splits.test_idx, plain_eval_transform(cfg))
    return (_loader(tr, bs, True, cfg, drop_last=True), _loader(va, ebs, False, cfg), _loader(te, ebs, False, cfg))
