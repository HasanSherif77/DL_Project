"""Our own CNN encoder, trained completely from scratch (the baseline required by the brief).

A small ResNet: a convolutional stem followed by four stages of residual basic blocks.
Residual connections + BatchNorm make it trainable from random initialisation on ~5k images,
and the final feature map is directly usable by a U-Net decoder (colourisation) or a caption
decoder (Milestone 2).
"""
from __future__ import annotations

import torch
from torch import nn

from .base import BaseEncoder


class BasicBlock(nn.Module):
    """conv3x3-BN-ReLU-conv3x3-BN + shortcut, then ReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class ScratchResNetEncoder(BaseEncoder):
    def __init__(self, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2), stem_channels: int = 32):
        super().__init__()
        if len(widths) != len(blocks):
            raise ValueError("widths and blocks must have the same length")
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(stem_channels, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )
        stages = []
        in_ch = widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            layers = [BasicBlock(in_ch, w, stride=1 if i == 0 else 2)]
            layers += [BasicBlock(w, w) for _ in range(n - 1)]
            stages.append(nn.Sequential(*layers))
            in_ch = w
        self.stages = nn.Sequential(*stages)
        self.out_channels = in_ch
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():  # start every residual branch as (almost) identity
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def forward_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        """[stem (1/2), stage1 (1/4), stage2 (1/8), stage3 (1/16), stage4 (1/32)]."""
        x = self.stem[:-1](x)          # everything except the max-pool
        feats = [x]
        x = self.stem[-1](x)
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.stages[-1][-1]
