"""Common interface of every visual encoder.

The same encoder object is the backbone of all three project tasks (classification now,
colourisation and captioning in Milestone 2), so anything that needs image features should
depend on :class:`BaseEncoder`, never on a concrete network. That is what makes encoders swappable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn


class BaseEncoder(nn.Module, ABC):
    out_channels: int  # channels of the final feature map

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Image batch ``[B,3,H,W]`` -> spatial feature map ``[B,C,h,w]``."""

    @property
    @abstractmethod
    def gradcam_layer(self) -> nn.Module:
        """The last convolutional block - the layer Grad-CAM explains."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled feature vector ``[B,C]`` (the 'latent code')."""
        return F.adaptive_avg_pool2d(self.forward_features(x), 1).flatten(1)
