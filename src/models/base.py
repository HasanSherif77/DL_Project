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

    def forward_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Feature maps from shallow (high resolution) to deep (low resolution).

        Used by the colourisation U-Net as skip connections. The default has no skips (only the
        final map); concrete encoders override it to expose their intermediate stages.
        """
        return [self.forward_features(x)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled feature vector ``[B,C]`` (the 'latent code')."""
        return F.adaptive_avg_pool2d(self.forward_features(x), 1).flatten(1)
