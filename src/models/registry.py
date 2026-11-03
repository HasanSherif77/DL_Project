"""Factory + registry: build any encoder / classifier from a config, or from a checkpoint.

To add a new encoder, write a class that extends ``BaseEncoder`` and register a factory::

    @register_encoder("my_encoder")
    def _make(model_cfg):
        return MyEncoder(**model_cfg.get("my_encoder", {}))
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from .backbones import SUPPORTED, TorchvisionEncoder
from .base import BaseEncoder
from .classifier import ImageClassifier
from .scratch_cnn import ScratchResNetEncoder

_ENCODERS: dict[str, Callable] = {}


def register_encoder(name: str):
    def deco(fn: Callable):
        _ENCODERS[name] = fn
        return fn

    return deco


@register_encoder("scratch_resnet")
def _scratch(model_cfg) -> BaseEncoder:
    s = dict(model_cfg.get("scratch", {}) or {})
    return ScratchResNetEncoder(
        widths=tuple(s.get("widths", (32, 64, 128, 256))),
        blocks=tuple(s.get("blocks", (2, 2, 2, 2))),
        stem_channels=int(s.get("stem_channels", 32)),
    )


def _make_tv(name: str):
    def factory(model_cfg) -> BaseEncoder:
        return TorchvisionEncoder(name, pretrained=bool(model_cfg.get("pretrained", True)))

    return factory


for _name in SUPPORTED:
    register_encoder(_name)(_make_tv(_name))


def available_encoders() -> list[str]:
    return sorted(_ENCODERS)


def build_encoder(model_cfg) -> BaseEncoder:
    name = model_cfg["name"]
    if name not in _ENCODERS:
        raise ValueError(f"Unknown encoder '{name}'. Available: {available_encoders()}")
    return _ENCODERS[name](model_cfg)


def build_classifier(cfg, num_classes: int) -> ImageClassifier:
    mcfg = cfg["model"]
    return ImageClassifier(build_encoder(mcfg), num_classes, dropout=float(mcfg.get("dropout", 0.0)))


def load_classifier_from_checkpoint(path: str | Path, device="cpu") -> tuple[ImageClassifier, dict]:
    """Rebuild the classifier stored in a checkpoint (no pretrained download is triggered)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cfg["model"]["pretrained"] = False  # the weights come from the checkpoint
    model = build_classifier(cfg, num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt
