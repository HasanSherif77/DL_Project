"""Where the raw records come from.

Everything downstream (EDA, datasets, loaders) only sees the :class:`RecordSource` interface, so
the default Hugging Face CUB dataset, your own folder of images (Section 3.2 of the brief) and
the offline synthetic dataset used by the tests are interchangeable.
"""
from __future__ import annotations

import colorsys
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw


def pretty_class_name(raw: str) -> str:
    """'001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    name = re.sub(r"^\d+\.", "", str(raw))
    return name.replace("_", " ").strip()


class RecordSource(ABC):
    """A list of (image, label[, description]) records."""

    class_names: list[str]
    has_captions: bool = False

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def get_image(self, idx: int, convert: bool = True) -> Image.Image:
        """Return the image. ``convert=True`` gives RGB, ``False`` the file's original mode."""

    @property
    @abstractmethod
    def labels(self) -> list[int]: ...

    def get_description(self, idx: int) -> str | None:
        return None

    def get_file_name(self, idx: int) -> str:
        return str(idx)


# --------------------------------------------------------------------------------------
# Hugging Face (default CUB-200-2011 + captions)
# --------------------------------------------------------------------------------------
class HFSource(RecordSource):
    def __init__(self, hf_dataset, class_names: list[str], labels: list[int]):
        self._ds = hf_dataset
        self.class_names = class_names
        self._labels = labels
        cols = set(hf_dataset.column_names)
        self.has_captions = "description" in cols
        self._has_fn = "file_name" in cols

    def __len__(self) -> int:
        return len(self._ds)

    def get_image(self, idx: int, convert: bool = True) -> Image.Image:
        img = self._ds[int(idx)]["image"]
        return img.convert("RGB") if convert else img

    @property
    def labels(self) -> list[int]:
        return self._labels

    def get_description(self, idx: int) -> str | None:
        return self._ds[int(idx)]["description"] if self.has_captions else None

    def get_file_name(self, idx: int) -> str:
        return str(self._ds[int(idx)]["file_name"]) if self._has_fn else str(idx)

    def descriptions(self) -> list[str]:
        """All description strings at once (fast: column access does not decode images)."""
        return list(self._ds["description"]) if self.has_captions else []

    def file_names(self) -> list[str]:
        return list(self._ds["file_name"]) if self._has_fn else [str(i) for i in range(len(self))]


def _label_names(ds) -> list[str]:
    """Per-row raw label names (works for ClassLabel ints and for plain strings)."""
    feature = ds.features.get("label")
    raw = list(ds["label"])
    if hasattr(feature, "names"):
        return [feature.names[int(v)] for v in raw]
    return [str(v) for v in raw]


def load_hf_sources(cfg) -> tuple[HFSource, HFSource]:
    from datasets import load_dataset

    dcfg = cfg["data"]
    cache = dcfg.get("cache_dir")
    train = load_dataset(dcfg["hf_train"], split="train", cache_dir=cache)
    test = load_dataset(dcfg["hf_test"], split="test", cache_dir=cache)

    feature = train.features.get("label")
    if hasattr(feature, "names"):
        raw_names = list(feature.names)
    else:
        raw_names = sorted(set(_label_names(train)))
    to_idx = {n: i for i, n in enumerate(raw_names)}

    def encode(ds) -> list[int]:
        out = []
        for n in _label_names(ds):
            if n not in to_idx:
                raise ValueError(f"Label '{n}' appears in the test split but not in the train split")
            out.append(to_idx[n])
        return out

    class_names = [pretty_class_name(n) for n in raw_names]
    return HFSource(train, class_names, encode(train)), HFSource(test, class_names, encode(test))


# --------------------------------------------------------------------------------------
# Folder of images:  root/<class_name>/<image>.jpg   (+ optional root/captions.json)
# --------------------------------------------------------------------------------------
_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FolderSource(RecordSource):
    def __init__(self, root: str | Path, class_names: list[str] | None = None):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Image folder not found: {self.root}")
        found = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.class_names = class_names or found
        to_idx = {n: i for i, n in enumerate(self.class_names)}
        self._files: list[Path] = []
        self._labels: list[int] = []
        for cname in found:
            if cname not in to_idx:
                continue
            for path in sorted((self.root / cname).rglob("*")):
                if path.suffix.lower() in _IMG_EXT:
                    self._files.append(path)
                    self._labels.append(to_idx[cname])
        captions_path = self.root / "captions.json"
        self._captions: Mapping[str, str] = {}
        if captions_path.exists():
            with open(captions_path, "r", encoding="utf-8") as handle:
                self._captions = json.load(handle)
        self.has_captions = bool(self._captions)

    def __len__(self) -> int:
        return len(self._files)

    def get_image(self, idx: int, convert: bool = True) -> Image.Image:
        img = Image.open(self._files[int(idx)])
        return img.convert("RGB") if convert else img

    @property
    def labels(self) -> list[int]:
        return self._labels

    def get_file_name(self, idx: int) -> str:
        return str(self._files[int(idx)].relative_to(self.root))

    def get_description(self, idx: int) -> str | None:
        return self._captions.get(self.get_file_name(idx)) if self.has_captions else None


# --------------------------------------------------------------------------------------
# Synthetic data: coloured shapes, deterministic, fully offline (tests and smoke runs)
# --------------------------------------------------------------------------------------
_COLOR_NAMES = ["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink"]
_SHAPES = ["rectangle", "ellipse", "triangle"]


class SyntheticSource(RecordSource):
    """Class ``c`` = a shape in a class-specific colour on a noisy background.

    Easy enough that a tiny CNN learns it in a few epochs, which makes it a good pipeline test.
    Some images are saved as grayscale and image sizes vary, like in real datasets.
    """

    def __init__(self, num_classes: int, per_class: int, image_size: int = 64, seed: int = 0,
                 split: str = "train"):
        self.num_classes = num_classes
        self.image_size = image_size
        self._seed = seed + (0 if split == "train" else 7919)
        self._labels = [i % num_classes for i in range(num_classes * per_class)]
        self.class_names = [f"class {c} ({_COLOR_NAMES[c % 8]} {_SHAPES[c % 3]})" for c in range(num_classes)]
        self.has_captions = True

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def labels(self) -> list[int]:
        return self._labels

    def get_image(self, idx: int, convert: bool = True) -> Image.Image:
        rng = np.random.RandomState(self._seed * 100003 + int(idx))
        label = self._labels[int(idx)]
        w = int(self.image_size * rng.uniform(1.0, 1.5))
        h = int(self.image_size * rng.uniform(1.0, 1.5))
        bg = int(rng.randint(60, 200))
        arr = np.clip(rng.normal(bg, 12, size=(h, w, 3)), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
        draw = ImageDraw.Draw(img)
        rgb = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(label / self.num_classes, 0.9, 0.95))
        sw, sh = int(w * rng.uniform(0.35, 0.55)), int(h * rng.uniform(0.35, 0.55))
        x0, y0 = int(rng.randint(0, max(1, w - sw))), int(rng.randint(0, max(1, h - sh)))
        box = [x0, y0, x0 + sw, y0 + sh]
        shape = _SHAPES[label % 3]
        if shape == "rectangle":
            draw.rectangle(box, fill=rgb)
        elif shape == "ellipse":
            draw.ellipse(box, fill=rgb)
        else:
            draw.polygon([(x0 + sw // 2, y0), (x0, y0 + sh), (x0 + sw, y0 + sh)], fill=rgb)
        if int(idx) % 20 == 0:  # a few grayscale files, like real datasets
            img = img.convert("L")
        return img.convert("RGB") if convert else img

    def get_description(self, idx: int) -> str:
        label = self._labels[int(idx)]
        color, shape = _COLOR_NAMES[label % 8], _SHAPES[label % 3]
        lines = [
            f"this bird is {color} with a {shape} pattern.",
            f"A {color.upper()} {shape} on the body ",          # messy: caps + trailing space
            f"this bird is {color} with a {shape} pattern.",     # exact duplicate
            f"the {color} brid has a {shape} marking",           # typo: brid
            "",                                                  # empty line
            "bird",                                              # too short
        ]
        return "\n".join(lines)

    def get_file_name(self, idx: int) -> str:
        return f"synthetic_{idx:05d}.png"


def build_sources(cfg) -> tuple[RecordSource, RecordSource]:
    """Return ``(train_source, test_source)`` according to ``cfg.data.source``."""
    dcfg = cfg["data"]
    kind = dcfg.get("source", "hf")
    if kind == "hf":
        return load_hf_sources(cfg)
    if kind == "folder":
        train = FolderSource(dcfg["folder"]["train_dir"])
        test = FolderSource(dcfg["folder"]["test_dir"], class_names=train.class_names)
        return train, test
    if kind == "synthetic":
        s = dcfg["synthetic"]
        seed = int(cfg.get("seed", 0))
        return (
            SyntheticSource(s["num_classes"], s["train_per_class"], s["image_size"], seed, "train"),
            SyntheticSource(s["num_classes"], s["test_per_class"], s["image_size"], seed, "test"),
        )
    raise ValueError(f"Unknown data.source '{kind}' (use hf | folder | synthetic)")
