"""Task 2.1 - colourisation model: our encoder + a U-Net decoder.

Input : the L (lightness) channel of a Lab image, i.e. the grayscale photo.
Output: the two colour channels (a, b), normalised to [-1, 1] by a tanh.

    L ──► gray 3-channel image ──► ENCODER (from Milestone 1) ──► features at 1/2 ... 1/32
                                                                       │ skip connections
    ab ◄── 1x1 conv ◄── [up + concat + conv] x N ◄─────────────────────┘

Why a U-Net? Colour must line up exactly with edges (a red crown must stop where the crown
stops). The deep features know WHAT is in the image ("this is a cardinal -> red"); the skip
connections give the decoder the high-resolution detail of WHERE things are. The full-resolution
L channel is concatenated at the last stage for the sharpest edges.

The encoder expects ImageNet-normalised RGB (that is how it was trained in Milestone 1), so the
grayscale input is copied into 3 channels and normalised the same way.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..data.color import to_grayscale_rgb
from .base import BaseEncoder


class ConvBlock(nn.Sequential):
    """(conv3x3 - BN - ReLU) x 2."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Upsample the deeper map to the skip's size, concatenate, then ConvBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetDecoder(nn.Module):
    def __init__(self, pyramid_channels: list[int], decoder_channels: list[int], out_channels: int = 2):
        super().__init__()
        deep_to_shallow = pyramid_channels[::-1]          # e.g. [512, 256, 128, 64, 64]
        n_up = len(deep_to_shallow) - 1
        widths = list(decoder_channels) + [decoder_channels[-1]] * max(0, n_up - len(decoder_channels))
        blocks, in_ch = [], deep_to_shallow[0]
        for skip_ch, w in zip(deep_to_shallow[1:], widths):
            blocks.append(UpBlock(in_ch, skip_ch, w))
            in_ch = w
        self.blocks = nn.ModuleList(blocks)
        final = widths[n_up] if len(widths) > n_up else max(16, in_ch // 2)
        self.final = ConvBlock(in_ch + 1, final)           # +1: the full-resolution L channel
        self.head = nn.Conv2d(final, out_channels, 1)
        # start from "no colour" (ab = 0, i.e. the grayscale baseline) instead of random strong colours
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, pyramid: list[torch.Tensor], L: torch.Tensor) -> torch.Tensor:
        feats = pyramid[::-1]
        x = feats[0]
        for block, skip in zip(self.blocks, feats[1:]):
            x = block(x, skip)
        x = F.interpolate(x, size=L.shape[-2:], mode="bilinear", align_corners=False)
        x = self.final(torch.cat([x, L / 100.0], dim=1))
        return torch.tanh(self.head(x))


class ColorizationModel(nn.Module):
    def __init__(self, encoder: BaseEncoder, decoder_channels=(256, 128, 64, 32),
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        with torch.no_grad():                               # find the channels of each pyramid level
            was_training = encoder.training
            encoder.eval()
            chans = [f.shape[1] for f in encoder.forward_pyramid(torch.zeros(1, 3, 64, 64))]
            encoder.train(was_training)
        self.pyramid_channels = chans
        self.decoder = UNetDecoder(chans, list(decoder_channels))
        self._encoder_frozen = False

    def encoder_input(self, L: torch.Tensor) -> torch.Tensor:
        """L [B,1,H,W] in 0..100 -> ImageNet-normalised gray RGB, as the encoder expects."""
        gray = to_grayscale_rgb(L)
        return (gray - self.mean) / self.std

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        """L [B,1,H,W] (0..100) -> predicted ab [B,2,H,W] in [-1,1]."""
        pyramid = self.encoder.forward_pyramid(self.encoder_input(L))
        return self.decoder(pyramid, L)

    # same freeze API as ImageClassifier, so the shared trainer can schedule it
    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = trainable
        self._encoder_frozen = not trainable
        if self._encoder_frozen:
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._encoder_frozen:
            self.encoder.eval()
        return self

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))
