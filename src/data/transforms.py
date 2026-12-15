"""Image transforms and the augmentation strategy.

Augmentation design for CUB (fine-grained birds):
  * RandomResizedCrop   - the bird is not always centred or the same size; crops force the model
                          to use several body parts, not only the one in the middle.
  * Horizontal flip     - a flipped bird is still the same species.
  * NO vertical flip    - upside-down birds do not occur and would only add unrealistic data.
  * Small rotation      - cameras are not perfectly level (<= 15-25 degrees).
  * MILD colour jitter  - colour is one of the most important cues for species, so we keep the
                          jitter small, especially hue (a red bird must stay red).
  * Random erasing      - only in the "strong" preset, simulates occlusion by branches/leaves.
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms as T

from ..utils.config import deep_merge

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PRESETS: dict[str, dict] = {
    "none": {},
    "light": {
        "random_resized_crop": {"scale": [0.7, 1.0], "ratio": [0.8, 1.25]},
        "hflip": 0.5,
    },
    "standard": {
        "random_resized_crop": {"scale": [0.5, 1.0], "ratio": [0.75, 1.3333]},
        "hflip": 0.5,
        "rotation": 15,
        "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02},
    },
    "strong": {
        "random_resized_crop": {"scale": [0.35, 1.0], "ratio": [0.7, 1.4286]},
        "hflip": 0.5,
        "rotation": 25,
        "color_jitter": {"brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "hue": 0.03},
        "random_erasing": 0.25,
    },
}


def _stats(cfg) -> tuple[tuple, tuple]:
    d = cfg["data"]
    return tuple(d.get("mean", IMAGENET_MEAN)), tuple(d.get("std", IMAGENET_STD))


def _sizes(cfg) -> tuple[int, int]:
    d = cfg["data"]
    size = int(d.get("image_size", 224))
    resize = int(d.get("resize_size") or round(size / 0.875))
    return size, resize


def build_eval_transform(cfg) -> T.Compose:
    """Deterministic: resize -> center crop -> tensor -> normalise."""
    size, resize = _sizes(cfg)
    mean, std = _stats(cfg)
    return T.Compose([T.Resize(resize), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])


def resolve_augmentation(cfg) -> dict:
    aug = dict(cfg["data"].get("augmentation", {}) or {})
    preset = aug.pop("preset", "standard")
    if preset not in PRESETS:
        raise ValueError(f"Unknown augmentation preset '{preset}'. Choose from {list(PRESETS)}")
    return deep_merge(PRESETS[preset], aug)


def build_train_transform(cfg) -> T.Compose:
    params = resolve_augmentation(cfg)
    if not params:
        return build_eval_transform(cfg)
    size, resize = _sizes(cfg)
    mean, std = _stats(cfg)
    ops: list = []
    rrc = params.get("random_resized_crop")
    if rrc:
        ops.append(T.RandomResizedCrop(size, scale=tuple(rrc["scale"]), ratio=tuple(rrc["ratio"])))
    else:
        ops += [T.Resize(resize), T.RandomCrop(size)]
    if params.get("hflip", 0) > 0:
        ops.append(T.RandomHorizontalFlip(p=float(params["hflip"])))
    if params.get("rotation", 0) > 0:
        ops.append(T.RandomRotation(float(params["rotation"])))
    if params.get("color_jitter"):
        ops.append(T.ColorJitter(**params["color_jitter"]))
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    if params.get("random_erasing", 0) > 0:
        ops.append(T.RandomErasing(p=float(params["random_erasing"]), scale=(0.02, 0.15)))
    return T.Compose(ops)


def denormalize(tensor: torch.Tensor, mean, std) -> np.ndarray:
    """Normalised CHW tensor -> float HWC array in [0, 1] for plotting."""
    m = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    s = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor.detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
