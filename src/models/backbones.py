"""Pretrained ImageNet encoders from torchvision, wrapped in the :class:`BaseEncoder` interface."""
from __future__ import annotations

from torch import nn
from torchvision import models as tvm

from .base import BaseEncoder

SUPPORTED = {
    "resnet18": tvm.resnet18,
    "resnet50": tvm.resnet50,
    "efficientnet_b0": tvm.efficientnet_b0,
    "convnext_tiny": tvm.convnext_tiny,
}


class TorchvisionEncoder(BaseEncoder):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        if name not in SUPPORTED:
            raise ValueError(f"Unsupported backbone '{name}'. Choose from {sorted(SUPPORTED)}")
        self.name = name
        # "DEFAULT" = the best available ImageNet weights (downloaded on first use)
        model = SUPPORTED[name](weights="DEFAULT" if pretrained else None)
        if name.startswith("resnet"):
            self.features = nn.Sequential(
                model.conv1, model.bn1, model.relu, model.maxpool,
                model.layer1, model.layer2, model.layer3, model.layer4,
            )
            self.out_channels = model.fc.in_features
            target = model.layer4[-1]
        elif name == "efficientnet_b0":
            self.features = model.features
            self.out_channels = model.classifier[1].in_features
            target = model.features[-1]
        else:  # convnext_tiny
            self.features = model.features
            self.out_channels = model.classifier[2].in_features
            target = model.features[-1]
        # stored in a list so the module is not registered a second time under another name
        self._target = [target]

    def forward_features(self, x):
        return self.features(x)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self._target[0]
