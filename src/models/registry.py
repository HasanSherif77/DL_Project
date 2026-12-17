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


def _plain(d) -> dict:
    from ..utils.config import to_plain

    return to_plain(d)


def rebuild_encoder(model_cfg) -> BaseEncoder:
    """Same architecture as ``model_cfg`` but WITHOUT downloading weights (they come from a checkpoint)."""
    model_cfg = dict(model_cfg)
    model_cfg["pretrained"] = False
    return build_encoder(model_cfg)


def build_task_encoder(cfg) -> tuple[BaseEncoder, dict]:
    """The visual encoder for Milestone 2 (colourisation / captioning).

    The brief asks for "your trained encoder" as the backbone, so the preferred source is a
    classification checkpoint from Milestone 1 (``encoder.checkpoint``). Its weights AND its
    architecture (model section of the stored config) are reused. Without a checkpoint the
    encoder is built from ``cfg.model`` (e.g. ImageNet weights) and a warning explains why.

    Returns ``(encoder, info)`` where ``info`` says where the weights came from (logged / saved).
    """
    import logging

    log = logging.getLogger(__name__)
    ecfg = cfg.get("encoder", {}) or {}
    path = ecfg.get("checkpoint")
    if path:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"encoder.checkpoint '{path}' not found. Train a classifier first "
                "(python -m src.cli train --task classification ...) or set encoder.checkpoint=null")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_cfg = _plain(ckpt["config"]["model"])
        model_cfg["pretrained"] = False          # weights come from the checkpoint
        encoder = build_encoder(model_cfg)
        prefix = "encoder."
        state = {k[len(prefix):]: v for k, v in ckpt["model_state"].items() if k.startswith(prefix)}
        encoder.load_state_dict(state)
        info = {"encoder_source": "classification_checkpoint", "encoder_checkpoint": str(path),
                "encoder_name": model_cfg["name"], "encoder_val_acc": ckpt.get("val_acc"),
                "model_cfg": model_cfg}
        log.info("encoder '%s' loaded from %s (val acc %.4f)", model_cfg["name"], path,
                 float(ckpt.get("val_acc") or float("nan")))
        return encoder, info
    model_cfg = cfg["model"]
    log.warning("encoder.checkpoint is not set: using '%s' (pretrained=%s) instead of the Milestone 1 "
                "encoder. Point encoder.checkpoint to outputs/runs/<run>/best.pt for the real runs.",
                model_cfg["name"], model_cfg.get("pretrained"))
    info = {"encoder_source": "imagenet" if model_cfg.get("pretrained") else "random_init",
            "encoder_checkpoint": None, "encoder_name": model_cfg["name"], "encoder_val_acc": None,
            "model_cfg": _plain(model_cfg)}
    return build_encoder(model_cfg), info
